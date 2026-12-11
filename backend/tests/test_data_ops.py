"""Whitelisted data operations: every result is labelled, complete, untruncated and computed in code."""
import pandas as pd
import pytest

from app.agents.data_agent import _covered_by_summary, _op_key
from app.schemas import DataOp
from app.services.data_ops import (
    MAX_GROUPS, MAX_RESULT_CHARS, execute_op, fmt_num, group_summary, op_facts, op_label,
)

# Correct values for the churn fixture (same per-run numbers as the user's churn CSV).
MEAN_TRAIN = {"LogisticRegression": 3.8167, "XGBoost": 36.65, "RandomForest": 58.6, "MLP": 151.4}
MEAN_RECALL = {"XGBoost": 0.8438, "MLP": 0.8008, "RandomForest": 0.7925, "LogisticRegression": 0.6827}


def op(**kw) -> DataOp:
    return DataOp(table="churn.csv", **kw)


ALL_OPS = [
    op(op="describe"),
    op(op="value_counts", column="model"),
    op(op="groupby_agg", column="train_time_sec", group_by="model", agg="mean"),
    op(op="groupby_agg", column="recall", group_by="model", agg="max"),
    op(op="groupby_agg", group_by="model", agg="count"),
    op(op="top_n", column="recall", n=3),
    op(op="correlation"),
    op(op="time_trend", column="recall", date_column="run_date", agg="mean", freq="M"),
]


# ---------------- labels ----------------
@pytest.mark.parametrize("o", ALL_OPS, ids=lambda o: f"{o.op}-{o.agg}")
def test_every_result_starts_with_its_operation(churn_df, o):
    out = execute_op(churn_df, o)
    assert out.startswith(f"Operation: {op_label(o)}.")


@pytest.mark.parametrize(
    "o, words",
    [
        (op(op="groupby_agg", column="recall", group_by="model", agg="mean"), "mean of recall per model"),
        (op(op="groupby_agg", column="recall", group_by="model", agg="min"), "min of recall per model"),
        (op(op="groupby_agg", column="recall", group_by="model", agg="max"), "max of recall per model"),
        (op(op="groupby_agg", group_by="model", agg="count"), "row count per model"),
        (op(op="top_n", column="recall", n=3), "top 3 individual rows by recall (highest first)"),
        (op(op="top_n", column="train_time_sec", n=2, ascending=True), "top 2 individual rows by train_time_sec (lowest first)"),
        (op(op="time_trend", column="recall", date_column="run_date", agg="mean"), "mean of recall per month (dates from run_date)"),
    ],
)
def test_label_names_the_aggregation(o, words):
    assert words in op_label(o)


def test_default_aggregation_is_mean_not_sum():
    assert DataOp(table="t", op="groupby_agg", column="x", group_by="g").agg == "mean"


# ---------------- groupby_agg: all groups, correct numbers, ranking in code ----------------
def test_groupby_mean_lists_every_group_with_correct_values(churn_df):
    out = execute_op(churn_df, op(op="groupby_agg", column="train_time_sec", group_by="model", agg="mean"))
    assert "all 4 groups shown" in out
    for model, mean in MEAN_TRAIN.items():
        assert model in out and fmt_num(mean) in out
    assert "Ranking by mean train_time_sec, highest to lowest: MLP (151.4) > RandomForest (58.6) > " \
           "XGBoost (36.65) > LogisticRegression (3.8167)" in out
    assert "Highest: MLP; lowest: LogisticRegression." in out


def test_groupby_shows_rows_per_group(churn_df):
    out = execute_op(churn_df, op(op="groupby_agg", column="recall", group_by="model", agg="mean"))
    table = [line for line in out.splitlines() if line.startswith("|") and "XGBoost" in line][0]
    assert table.split("|")[-2].strip() == "6"


def test_groupby_with_more_than_max_groups_says_so():
    df = pd.DataFrame({"g": [f"G{i:03d}" for i in range(MAX_GROUPS + 10)], "v": range(MAX_GROUPS + 10)})
    out = execute_op(df, DataOp(table="t", op="groupby_agg", column="v", group_by="g", agg="mean"))
    assert f"first {MAX_GROUPS} of {MAX_GROUPS + 10} groups" in out


def test_unknown_column_is_rejected(churn_df):
    with pytest.raises(ValueError, match="Unknown column"):
        execute_op(churn_df, op(op="groupby_agg", column="accuracy", group_by="model"))


# ---------------- top_n: single rows, not averages ----------------
def test_top_n_returns_single_rows_in_order(churn_df):
    out = execute_op(churn_df, op(op="top_n", column="recall", n=3))
    assert "single rows, not group averages" in out
    rows = [line for line in out.splitlines() if line.startswith("| EXP")]
    assert len(rows) == 3
    assert [r.split("|")[-2].strip() for r in rows] == ["0.877", "0.863", "0.854"]


def test_top_n_ascending_and_compact_columns(churn_df):
    out = execute_op(churn_df, op(op="top_n", column="train_time_sec", n=2, ascending=True))
    header = next(line for line in out.splitlines() if line.startswith("|"))
    assert "recall" not in header  # other numeric columns are left out
    assert "experiment_id" in header and "model" in header
    assert "3.1" in out and "3.2" in out and "LogisticRegression" in out


def test_top_n_is_limited_to_50_rows():
    df = pd.DataFrame({"id": [f"R{i}" for i in range(200)], "v": range(200)})
    out = execute_op(df, DataOp(table="t", op="top_n", column="v", n=500))
    assert sum(line.startswith("| R") for line in out.splitlines()) == 50


# ---------------- time_trend ----------------
def test_time_trend_names_aggregation_and_period(churn_df):
    out = execute_op(churn_df, op(op="time_trend", column="recall", date_column="run_date", agg="mean", freq="M"))
    assert "mean_recall" in out and "per month" in out
    periods = [line.split("|")[1].strip() for line in out.splitlines() if line.startswith("| 2026")]
    assert periods == sorted(periods) and len(periods) == 3


# ---------------- no truncation ----------------
@pytest.mark.parametrize("o", ALL_OPS, ids=lambda o: f"{o.op}-{o.agg}")
def test_normal_results_are_not_truncated(churn_df, o):
    out = execute_op(churn_df, o)
    assert "[result truncated]" not in out and len(out) <= MAX_RESULT_CHARS


def test_oversized_result_is_cut_with_a_visible_marker():
    df = pd.DataFrame({f"col_{i}_{'x' * 30}": range(5) for i in range(60)})
    out = execute_op(df, DataOp(table="t", op="describe"))
    assert out.endswith("…[result truncated]")
    assert len(out) <= MAX_RESULT_CHARS + len("\n…[result truncated]")


def test_summary_results_are_not_truncated(churn_df):
    for _, content, _ in group_summary(churn_df):
        assert "[result truncated]" not in content


# ---------------- per-group summary ----------------
def test_group_summary_has_mean_min_max_for_every_group(churn_df):
    results = group_summary(churn_df, ["model"])
    titles = [t for t, _, _ in results]
    assert titles == ["mean/min/max of train_time_sec per model (all groups)",
                      "mean/min/max of recall per model (all groups)"]
    _, content, facts = results[1]
    assert content.startswith("Operation: per-model summary of recall over all rows (all 4 groups).")
    assert "min/max = single-row extremes, not averages" in content
    mean = next(f for f in facts if f["agg"] == "mean" and f["group_by"] == "model")["values"]
    assert {k: round(v, 4) for k, v in mean.items()} == MEAN_RECALL
    assert next(f for f in facts if f["agg"] == "max")["values"]["XGBoost"] == 0.877
    assert next(f for f in facts if f["agg"] == "min")["values"]["RandomForest"] == 0.769
    assert next(f for f in facts if f["agg"] == "count")["values"] == {m: 6.0 for m in MEAN_RECALL}


def test_group_summary_facts_are_exact_not_rounded(churn_df):
    _, _, facts = group_summary(churn_df, ["model"])[0]
    lr = next(f for f in facts if f["agg"] == "mean")["values"]["LogisticRegression"]
    assert lr == pytest.approx(22.9 / 6, abs=1e-12)


def test_group_summary_ranking_is_computed_in_code(churn_df):
    _, content, _ = group_summary(churn_df, ["model"])[1]
    assert ("Ranking by mean recall, highest to lowest: XGBoost (0.8438) > MLP (0.8008) > "
            "RandomForest (0.7925) > LogisticRegression (0.6827).") in content


def test_group_summary_without_a_grouping_column_is_empty():
    assert group_summary(pd.DataFrame({"a": [1, 2], "b": [3, 4]})) == []


# ---------------- facts behind groupby results ----------------
def test_op_facts_for_groupby(churn_df):
    facts = op_facts(churn_df, op(op="groupby_agg", column="train_time_sec", group_by="model", agg="median"))
    assert facts[0]["agg"] == "median" and facts[0]["values"]["XGBoost"] == pytest.approx(36.05)


@pytest.mark.parametrize("o", [op(op="top_n", column="recall"), op(op="groupby_agg", group_by="model", agg="count")])
def test_no_facts_where_values_are_not_group_aggregates(churn_df, o):
    assert op_facts(churn_df, o) == []


# ---------------- number formatting ----------------
@pytest.mark.parametrize(
    "value, shown",
    [(3.816666, "3.8167"), (36.65, "36.65"), (151.4, "151.4"), (0.84383, "0.8438"), (2.0, "2"), (12345.67, "12345.7")],
)
def test_fmt_num(value, shown):
    assert fmt_num(value) == shown


# ---------------- duplicate removal in the data agent ----------------
def test_groupby_ops_differing_only_in_n_or_order_are_duplicates():
    a = op(op="groupby_agg", column="recall", group_by="model", agg="mean", n=5)
    b = op(op="groupby_agg", column="recall", group_by="model", agg="mean", n=10, ascending=True)
    assert _op_key(a) == _op_key(b)
    assert _op_key(a) != _op_key(op(op="groupby_agg", column="recall", group_by="model", agg="median"))


def test_top_n_with_a_different_n_is_a_different_result():
    assert _op_key(op(op="top_n", column="recall", n=3)) != _op_key(op(op="top_n", column="recall", n=5))


def test_mean_min_max_already_in_the_summary_are_skipped():
    covered = {("churn.csv", "model", "recall")}
    for agg in ("mean", "min", "max"):
        assert _covered_by_summary(op(op="groupby_agg", column="recall", group_by="model", agg=agg), covered)
    assert not _covered_by_summary(op(op="groupby_agg", column="recall", group_by="model", agg="median"), covered)
    assert not _covered_by_summary(op(op="top_n", column="recall"), covered)

