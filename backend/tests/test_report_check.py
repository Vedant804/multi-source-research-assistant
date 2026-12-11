import pytest

from app.agents.report_check import append_check_notes, check_report, counts_toward_fallback
from app.services.data_ops import group_summary


@pytest.fixture
def evidence(churn_df):
    """F1 = train_time_sec summary, F2 = recall summary, as the data agent builds them."""
    out = []
    for n, (title, content, facts) in enumerate(group_summary(churn_df), 1):
        out.append({"id": f"F{n}", "type": "data", "title": title, "ref": "churn.csv", "content": content, "facts": facts})
    assert [e["title"].split(" of ")[1].split(" per")[0] for e in out] == ["train_time_sec", "recall"]
    return out


def check(text, evidence, discrepancies=None):
    return check_report(text, evidence, discrepancies)


def test_correct_report_is_unchanged(evidence):
    text = (
        "Logistic Regression trains the fastest, with a mean training time of 3.817 seconds [F1].\n"
        "XGBoost has the highest mean recall at 0.8438, followed by MLP at 0.8008 [F2].\n"
        "XGBoost averages roughly 37 seconds per run [F1]."
    )
    out, issues = check(text, evidence)
    assert issues == []
    assert out == text


def test_wrong_mean_is_corrected(evidence):
    out, issues = check("Random Forest has a mean recall of 0.85 [F2].", evidence)
    assert "0.7925" in out and "0.85" not in out
    assert len(issues) == 1 and issues[0].fixed


def test_min_reported_as_mean_is_corrected(evidence):
    # 3.1 is LogisticRegression's fastest single run, not its average.
    out, issues = check("Logistic Regression has an average training time of 3.1 seconds [F1].", evidence)
    assert "3.8167" in out
    assert issues[0].fixed


def test_flipped_ranking_is_corrected(evidence):
    out, issues = check("Random Forest achieves the highest recall [F2].", evidence)
    assert out.startswith("XGBoost achieves the highest recall")
    assert issues[0].kind == "ranking" and issues[0].fixed


def test_fastest_uses_lowest_training_time(evidence):
    out, _ = check("MLP trains the fastest [F1].", evidence)
    assert out.startswith("Logistic Regression trains the fastest")
    out, issues = check("MLP is the slowest model to train [F1].", evidence)
    assert issues == []


def test_ranking_with_ranking_fix_then_value_fix(evidence):
    out, issues = check("Random Forest has the highest mean recall at 0.85 [F2].", evidence)
    assert out.startswith("XGBoost has the highest mean recall at 0.8438")
    assert {i.kind for i in issues} == {"ranking", "value"}


def test_document_claims_are_left_alone(evidence):
    text = "The report claims Random Forest has the highest recall of 0.85 [D1]."
    out, issues = check(text, evidence)
    assert out == text and issues == []
    text = "The report claims Random Forest has the highest recall, but the data shows XGBoost [D1][F2]."
    assert check(text, evidence) == (text, [])


def test_uncited_attribution_is_not_corrected(evidence):
    text = "The project report asserts that Random Forest achieved the highest recall."
    assert check(text, evidence) == (text, [])


def test_value_without_aggregation_is_only_flagged(evidence):
    out, issues = check("XGBoost recall reached 0.95 [F2].", evidence)
    assert out == "XGBoost recall reached 0.95 [F2]."
    assert len(issues) == 1 and not issues[0].fixed


def test_single_run_values_are_accepted(evidence):
    out, issues = check("XGBoost's best single run reached a recall of 0.877 [F2].", evidence)
    assert issues == []


def test_citation_f1_is_not_the_f1_metric(evidence):
    out, issues = check("MLP has a mean recall of 0.8008 [F1][F2].", evidence)
    assert issues == []


def test_table_values_and_missing_rows(evidence):
    table = (
        "| Model | Rows | Mean Recall | Min Recall | Max Recall |\n"
        "| :--- | :--- | :--- | :--- | :--- |\n"
        "| XGBoost | 6 | 0.8438 | 0.821 | 0.877 |\n"
        "| MLP | 6 | 0.9 | 0.775 | 0.825 |\n"
        "| Random Forest | 6 | 0.7925 | 0.769 | 0.824 |\n"
        "\n*(Source data: [F2])*"
    )
    out, issues = check(table, evidence)
    assert "| MLP | 6 | 0.8008 | 0.775 | 0.825 |" in out
    assert "| Logistic Regression | 6 | 0.6827 | 0.662 | 0.701 |" in out
    assert sorted(i.kind for i in issues) == ["table", "value"]
    assert all(i.fixed for i in issues)


def test_uncited_table_is_flagged_not_changed(evidence):
    table = (
        "| Model | Mean Recall |\n|---|---|\n| XGBoost | 0.9 |\n| MLP | 0.8008 |\n"
        "| RandomForest | 0.7925 |\n| LogisticRegression | 0.6827 |"
    )
    out, issues = check(table, evidence)
    assert out == table
    assert len(issues) == 1 and not issues[0].fixed


def test_missing_discrepancy_is_added_to_caveats(evidence):
    disc = [{"document_claim": "Random Forest had the highest recall.", "document_evidence_id": "D1",
             "data_finding": "XGBoost has the highest mean recall (0.8438).", "data_evidence_ids": ["F2"]}]
    report = "# Title\n\n## Key Findings\n- XGBoost leads [F2].\n\n## Caveats & Limitations\nSmall sample.\n"
    out, issues = check(report, evidence, disc)
    assert [i.kind for i in issues] == ["discrepancy"]
    final = append_check_notes(out, issues)
    caveats = final.split("## Caveats & Limitations")[1]
    assert "[D1] states: Random Forest had the highest recall." in caveats and "[F2]" in caveats

    stated = report.replace("Small sample.", "The report [D1] says Random Forest leads on recall; the data [F2] shows XGBoost.")
    assert check(stated, evidence, disc)[1] == []


def test_many_problems_count_toward_fallback(evidence):
    text = "\n".join(
        [
            "Random Forest achieves the highest recall [F2].",
            "MLP trains the fastest [F1].",
            "MLP has a mean recall of 0.5 [F2].",
            "XGBoost has a mean training time of 99 seconds [F1].",
        ]
    )
    _, issues = check(text, evidence)
    assert counts_toward_fallback(issues) == 4


def test_no_data_evidence_means_no_check():
    text = "Random Forest achieves the highest recall."
    assert check_report(text, [], None) == (text, [])


def test_single_row_value_without_aggregation_is_accepted(evidence):
    # 0.863 is one XGBoost run (not its mean, min or max).
    text = "Individual high-recall rows such as EXP-014 (0.863) belong to XGBoost [F2]."
    assert check(text, evidence) == (text, [])


def test_single_row_value_called_a_mean_is_still_corrected(evidence):
    out, issues = check("XGBoost has a mean recall of 0.863 [F2].", evidence)
    assert "0.8438" in out and issues[0].fixed


def test_number_belongs_to_group_named_after_it(evidence):
    text = "Mean training times range from 3.82 seconds for Logistic Regression to 151.40 seconds for MLP [F1]."
    assert check(text, evidence) == (text, [])


def test_table_cells_with_citations(evidence):
    table = (
        "| Model | Mean Training Time (s) | Mean Recall |\n|---|---|---|\n"
        "| **MLP** | 151.40 [F1] | 0.95 [F2] |\n| **XGBoost** | 36.65 [F1] | 0.8438 [F2] |\n"
        "| **RandomForest** | 58.6 [F1] | 0.7925 [F2] |\n| **LogisticRegression** | 3.817 [F1] | 0.6827 [F2] |"
    )
    out, issues = check(table, evidence)
    assert "| **MLP** | 151.40 [F1] | 0.8008 [F2] |" in out
    assert len(issues) == 1 and issues[0].fixed


def test_table_column_with_document_figures_is_skipped(evidence):
    table = (
        "| Model | Report claim (recall) | Data mean recall |\n|---|---|---|\n"
        "| RandomForest | 0.86 | 0.7925 |\n| XGBoost | 0.84 | 0.8438 |\n"
        "| MLP | 0.80 | 0.8008 |\n| LogisticRegression | 0.68 | 0.6827 |\n\nSource: [F2]"
    )
    assert check(table, evidence) == (table, [])


def test_aggregation_carries_along_a_list(evidence):
    text = "Mean training times range from 3.82 seconds for Logistic Regression to 115.40 seconds for MLP [F1]."
    out, issues = check(text, evidence)
    assert "151.4 seconds for MLP" in out and issues[0].fixed


def test_table_citing_data_is_checked_even_after_a_document_paragraph(evidence):
    table = (
        "The project report picks XGBoost [D1].\n\n"
        "| Model | Mean Recall |\n|---|---|\n| XGBoost | 0.8438 [F2] |\n| MLP | 0.88 [F2] |\n"
        "| RandomForest | 0.7925 [F2] |"
    )
    out, issues = check(table, evidence)
    assert "| MLP | 0.8008 [F2] |" in out
    assert "| LogisticRegression | 0.6827 |" in out
    assert sorted(i.kind for i in issues) == ["table", "value"]


# ---------- values stored in percent, several groupings (cloud provider data) ----------
@pytest.fixture
def cloud_evidence():
    import pandas as pd

    from app.services.data_ops import DataOp, execute_op, op_facts

    df = pd.DataFrame(
        {
            "provider": ["AWS", "AWS", "GCP", "GCP", "Azure", "Azure"],
            "region": ["Mumbai", "Frankfurt", "Mumbai", "Frankfurt", "Mumbai", "Frankfurt"],
            "uptime_pct": [99.97, 99.98, 99.96, 99.95, 99.93, 99.52],
            "p95_latency_ms": [120.1, 121.4, 109.6, 109.75, 138.2, 212.4],
        }
    )
    out = []
    for n, (title, content, facts) in enumerate(group_summary(df), 1):  # groups by region (fewest values)
        out.append({"id": f"F{n}", "type": "data", "title": title, "ref": "c.csv", "content": content, "facts": facts})
    for col in ("uptime_pct", "p95_latency_ms"):
        op = DataOp(table="c.csv", op="groupby_agg", column=col, group_by="provider", agg="mean")
        out.append({"id": f"F{len(out) + 1}", "type": "data", "title": col, "ref": "c.csv",
                    "content": execute_op(df, op), "facts": op_facts(df, op)})
    return out


def test_percent_values_are_not_rescaled(cloud_evidence):
    text = "AWS has the highest average uptime at 99.975% [F3]."
    assert check(text, cloud_evidence) == (text, [])
    out, issues = check("GCP has a mean uptime of 99.99% [F3].", cloud_evidence)
    assert "99.955%" in out and issues[0].fixed


def test_groupings_are_not_mixed(cloud_evidence):
    table = (
        "| Provider | Mean Uptime (%) | Mean p95 Latency (ms) |\n|---|---|---|\n"
        "| AWS | 99.975 [F3] | 120.75 [F4] |\n| GCP | 99.955 [F3] | 109.675 [F4] |\n"
        "| Azure | 99.725 [F3] | 175.3 [F4] |"
    )
    assert check(table, cloud_evidence) == (table, [])  # no "missing Mumbai/Frankfurt"
    text = "The worst month was Azure in the Frankfurt region with an uptime of 99.52% [F5]."
    assert check(text, cloud_evidence) == (text, [])  # Frankfurt's minimum


def test_double_rounding_of_displayed_value_is_accepted(cloud_evidence):
    # GCP mean latency 109.675 may be displayed as 109.6750; 109.68 is a fair rounding of it.
    assert check("GCP has a mean p95 latency of 109.68 ms [F4].", cloud_evidence)[1] == []


def test_table_of_individual_rows_is_not_checked_for_missing_groups(cloud_evidence):
    table = "| Provider | Region | Uptime (%) |\n|---|---|---|\n| Azure | Frankfurt | 99.52 [F5] |\n"
    assert check(table, cloud_evidence) == (table, [])


def test_single_row_value_found_through_another_grouping(cloud_evidence):
    text = "The single worst record was Azure in the Frankfurt region, with an uptime of 99.52% [F5]."
    assert check(text, cloud_evidence) == (text, [])


def test_count_columns_are_not_checked_as_metric_values(cloud_evidence):
    table = (
        "| Provider | Number of records | Mean Uptime (%) |\n|---|---|---|\n"
        "| AWS | 2 | 99.975 [F3] |\n| GCP | 2 | 99.955 [F3] |\n| Azure | 2 | 99.725 [F3] |"
    )
    assert check(table, cloud_evidence) == (table, [])


def test_range_after_a_mean_is_not_read_as_the_mean(evidence):
    # Seen in a real report: the range of single runs was "corrected" to the mean.
    text = (
        "Logistic Regression records a mean training time of 3.82 seconds "
        "(ranging from 3.1 to 4.4 seconds per run) [F1].\n"
        "XGBoost has a mean recall of 0.8438 with single-run values reaching up to 0.877 [F2]."
    )
    out, issues = check(text, evidence)
    assert issues == [] and out == text


def test_wrong_range_end_is_still_flagged(evidence):
    out, issues = check("Logistic Regression's training time ranges from 3.1 to 9.9 seconds per run [F1].", evidence)
    assert len(issues) == 1 and not issues[0].fixed and "9.9" in out


@pytest.fixture
def model_evidence():
    import pandas as pd

    df = pd.DataFrame({
        "base_model": ["Qwen2.5-7B"] * 2 + ["Llama-3.1-8B"] * 2 + ["Mistral-7B"] * 2 + ["Phi-3-mini"] * 2,
        "eval_accuracy": [0.83, 0.8314, 0.80, 0.746, 0.80, 0.8024, 0.77, 0.7726],
    })
    return [{"id": f"F{n}", "type": "data", "title": t, "ref": "ft.csv", "content": c, "facts": f}
            for n, (t, c, f) in enumerate(group_summary(df, ["base_model"]), 1)]


def test_dotted_model_names_are_recognised(model_evidence):
    out, issues = check("Qwen2.5-7B has the highest mean eval accuracy at 0.95 [F1].", model_evidence)
    assert "0.8307" in out and issues[0].fixed


def test_table_with_dotted_names_gets_no_duplicate_rows(model_evidence):
    table = (
        "| Base Model | Mean Eval Accuracy |\n|---|---|\n"
        "| Qwen2.5-7B | 0.8307 [F1] |\n| Mistral-7B | 0.8012 [F1] |\n"
        "| Llama-3.1-8B | 0.773 [F1] |\n| Phi-3-mini | 0.7713 [F1] |"
    )
    out, issues = check(table, model_evidence)
    assert issues == [] and out == table
