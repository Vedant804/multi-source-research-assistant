import pandas as pd
import pytest

# Same per-run values as the churn experiment CSV (train_time_sec and recall only).
TRAIN = {
    "LogisticRegression": [4.3, 4.0, 3.1, 3.9, 3.2, 4.4],
    "RandomForest": [64.9, 51.2, 55.9, 61.7, 46.4, 71.5],
    "XGBoost": [39.5, 45.8, 38.0, 30.2, 32.3, 34.1],
    "MLP": [194.5, 112.8, 134.9, 145.8, 170.6, 149.8],
}
RECALL = {
    "LogisticRegression": [0.685, 0.695, 0.688, 0.662, 0.701, 0.665],
    "RandomForest": [0.769, 0.801, 0.772, 0.804, 0.785, 0.824],
    "XGBoost": [0.822, 0.863, 0.854, 0.877, 0.821, 0.826],
    "MLP": [0.775, 0.790, 0.825, 0.795, 0.798, 0.822],
}


@pytest.fixture
def churn_df() -> pd.DataFrame:
    rows = []
    i = 1
    for model in TRAIN:
        for t, r in zip(TRAIN[model], RECALL[model]):
            rows.append({"experiment_id": f"EXP-{i:03d}", "model": model, "train_time_sec": t,
                         "recall": r, "run_date": f"2026-0{1 + i % 3}-{10 + i % 9}"})
            i += 1
    return pd.DataFrame(rows)
