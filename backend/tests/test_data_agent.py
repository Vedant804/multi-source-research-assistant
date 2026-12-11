"""The data agent end to end, with the language model replaced: no duplicate results, every result labelled."""
import asyncio

from app.agents import data_agent
from app.schemas import DataOp, DataPlan


def run_agent(monkeypatch, tmp_path, churn_df, plans, query="Compare the models on recall and training time"):
    path = tmp_path / "churn.csv"
    churn_df.to_csv(path, index=False)
    tables = [{"name": "churn.csv", "rows": len(churn_df),
               "columns": [{"name": c, "dtype": str(t)} for c, t in churn_df.dtypes.items()], "sample": []}]
    events = []

    async def fake_files(session_id):
        return [{"path": str(path), "tables": tables}]

    class FakePlanner:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, messages):
            plan = plans[self.calls % len(plans)]
            self.calls += 1
            return DataPlan(operations=[op.model_copy() for op in plan])

    async def fake_summary(question, evidence):
        return f"summary of {len(evidence)} results"

    monkeypatch.setattr(data_agent, "get_data_files", fake_files)
    monkeypatch.setattr(data_agent, "structured", lambda schema: FakePlanner())
    monkeypatch.setattr(data_agent, "summarize_task", fake_summary)
    monkeypatch.setattr(data_agent, "emit", lambda **e: events.append(e))

    tasks = [{"id": f"t{i}", "agent": "data", "question": f"question {i}"} for i in range(1, len(plans) + 1)]
    state = {"query": query, "session_id": "s", "plan": {"tasks": tasks}}
    return asyncio.run(data_agent.data_agent_node(state)), events


MEAN_RECALL = DataOp(table="churn.csv", op="groupby_agg", column="recall", group_by="model", agg="mean")
TOP_RECALL = DataOp(table="churn.csv", op="top_n", column="recall", n=3)
MEDIAN_TIME = DataOp(table="churn.csv", op="groupby_agg", column="train_time_sec", group_by="model", agg="median")


def test_duplicate_operations_across_tasks_appear_once(monkeypatch, tmp_path, churn_df):
    # Both tasks plan the same three operations; the mean is already in the summary.
    out, _ = run_agent(monkeypatch, tmp_path, churn_df, [[MEAN_RECALL, TOP_RECALL, MEDIAN_TIME]] * 2)
    ev = out["data_evidence"]
    titles = [e["title"] for e in ev]
    assert len(titles) == len(set(titles))
    assert len({e["content"] for e in ev}) == len(ev)
    assert sum("top 3 individual rows by recall" in t for t in titles) == 1
    assert sum("median of train_time_sec" in t for t in titles) == 1
    assert not any(t.startswith("mean of recall per model") for t in titles)  # covered by the summary
    assert [e["id"] for e in ev] == [f"F{i}" for i in range(1, len(ev) + 1)]


def test_every_result_is_labelled_and_complete(monkeypatch, tmp_path, churn_df):
    out, _ = run_agent(monkeypatch, tmp_path, churn_df, [[TOP_RECALL, MEDIAN_TIME]])
    for e in out["data_evidence"]:
        assert e["content"].startswith("Operation: ")
        assert "[result truncated]" not in e["content"]
        assert e["type"] == "data" and e["ref"] == "churn.csv"
    summary = [e for e in out["data_evidence"] if e["task_id"] == data_agent.SHARED]
    assert len(summary) == 2  # train_time_sec and recall, all groups
    for e in summary:
        assert all(m in e["content"] for m in ("LogisticRegression", "RandomForest", "XGBoost", "MLP"))
        assert e["facts"]


def test_sum_of_a_rate_is_run_as_a_mean(monkeypatch, tmp_path, churn_df):
    sum_recall = DataOp(table="churn.csv", op="groupby_agg", column="recall", group_by="experiment_id", agg="sum")
    out, _ = run_agent(monkeypatch, tmp_path, churn_df, [[sum_recall]])
    titles = [e["title"] for e in out["data_evidence"]]
    assert any(t.startswith("mean of recall per experiment_id") for t in titles)
    assert not any("sum of recall" in t for t in titles)


def test_every_task_gets_the_shared_summary(monkeypatch, tmp_path, churn_df):
    out, _ = run_agent(monkeypatch, tmp_path, churn_df, [[TOP_RECALL], [MEDIAN_TIME]])
    assert [f["task_id"] for f in out["data_findings"]] == ["t1", "t2"]
    # each finding was written from its own result plus the 2 shared summary results
    assert all(f["summary"] == "summary of 3 results" for f in out["data_findings"])


def test_named_single_row_is_attached(monkeypatch, tmp_path, churn_df):
    out, _ = run_agent(monkeypatch, tmp_path, churn_df, [[]], query="Why is EXP-022 slower than the other MLP runs?")
    rows = [e for e in out["data_evidence"] if e["title"].startswith("rows mentioning exp-022")]
    assert len(rows) == 1 and "170.6" in rows[0]["content"]
    assert all(set(e["names"]) == {"exp-022", "mlp"} for e in out["data_evidence"])


def test_unknown_table_is_skipped_not_fatal(monkeypatch, tmp_path, churn_df):
    bad = DataOp(table="other.csv", op="top_n", column="recall")
    out, events = run_agent(monkeypatch, tmp_path, churn_df, [[bad]])
    assert not any(e.get("status") == "error" for e in events)
    assert out["data_evidence"]  # the summary of the real table is still there
