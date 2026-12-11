import pandas as pd

from app.services.data_ops import pick_group_column, preferred_groups


def test_summary_groups_by_the_column_the_question_is_about():
    df = pd.DataFrame({"provider": list("ABCDABCD"), "region": list("XYXYXYXY"), "v": range(8)})
    assert pick_group_column(df) == "region"  # fewest values, when nothing else is known
    prefer = preferred_groups(df, "Which provider has the best uptime?", [])
    assert pick_group_column(df, prefer) == "provider"
    assert preferred_groups(df, "compare the numbers", ["provider"]) == ["provider"]


def test_date_like_columns_are_not_groupings():
    df = pd.DataFrame({"month": ["2026-01", "2026-02"] * 4, "provider": list("ABCDABCD"), "v": range(8)})
    prefer = preferred_groups(df, "Which provider had the worst month?", ["provider"])
    assert prefer == ["provider"]
    assert pick_group_column(df, prefer) == "provider"


def test_sum_of_a_percentage_becomes_mean():
    from app.schemas import DataOp
    from app.services.data_ops import sanitize_op

    assert sanitize_op(DataOp(table="t", op="groupby_agg", column="uptime_pct", group_by="p", agg="sum")).agg == "mean"
    assert sanitize_op(DataOp(table="t", op="groupby_agg", column="incidents", group_by="p", agg="sum")).agg == "sum"
    assert DataOp(table="t", op="groupby_agg", column="x", group_by="p").agg == "mean"


def test_matching_rows_returns_named_single_rows():
    from app.services.data_ops import matching_rows

    df = pd.DataFrame({
        "run_id": [f"RUN-{i:03d}" for i in range(1, 31)],
        "method": ["LoRA"] * 30,
        "acc": [0.8] * 7 + [0.412] + [0.8] * 22,
    })
    title, content, facts = matching_rows(df, [["run-008"]])
    assert "RUN-008" in content and "0.412" in content and "not group averages" in content
    assert "RUN-007" not in content
    acc = next(f for f in facts if f["metric"] == "acc" and f["group_by"] == "run_id")
    assert acc["values"] == {"RUN-008": [0.412]}
    # A group name matching every row is left to the group summaries.
    assert matching_rows(df, [["lora"]]) is None
    assert matching_rows(df, [["zorvex", "telecom"]]) is None
