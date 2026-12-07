import numpy as np
import pandas as pd
import pytest

from src.pipeline import (
    check_quality_gates,
    preprocess,
    save_artifacts,
    train_model,
)


def _make_synthetic_df(n_rows: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {
            "subscriber_key": [f"sub_{i}" for i in range(n_rows)],
            "churned": [i % 2 for i in range(n_rows)],
            "total_duration": rng.uniform(10, 500, n_rows),
            "avg_duration": rng.uniform(1, 50, n_rows),
            "total_bytes": rng.uniform(100, 10000, n_rows),
            "avg_bytes": rng.uniform(10, 1000, n_rows),
            "total_charge": rng.uniform(50, 1500, n_rows),
            "avg_charge": rng.uniform(5, 150, n_rows),
            "total_calls": rng.integers(1, 100, n_rows),
            "roaming_share": rng.uniform(0, 1, n_rows),
            "unique_nodes": rng.integers(1, 10, n_rows),
            "unique_regions": rng.integers(1, 5, n_rows),
            "main_service": ["voice"] * n_rows,
            "main_tariff": ["basic"] * n_rows,
            "ticket_count": rng.integers(0, 5, n_rows),
            "main_category": ["tech"] * n_rows,
            "main_channel": ["app"] * n_rows,
            "retention_contact": rng.integers(0, 2, n_rows),
            "main_node": ["node_1"] * n_rows,
            "first_call_hour": rng.integers(0, 24, n_rows),
            "last_call_hour": rng.integers(0, 24, n_rows),
            "active_days": rng.integers(1, 30, n_rows),
            "calls_per_day": rng.uniform(0.1, 10, n_rows),
            "days_since_last_call": rng.integers(0, 30, n_rows),
            "bytes_per_call": rng.uniform(10, 500, n_rows),
            "charge_per_call": rng.uniform(1, 50, n_rows),
            "duration_per_call": rng.uniform(1, 30, n_rows),
            "log_total_bytes": rng.uniform(1, 10, n_rows),
            "log_total_duration": rng.uniform(1, 6, n_rows),
            "log_total_calls": rng.uniform(0, 5, n_rows),
        }
    )


def test_preprocess_removes_negative_duration():
    df = _make_synthetic_df(20)
    bad_rows = _make_synthetic_df(2)
    bad_rows["subscriber_key"] = ["bad_1", "bad_2"]
    bad_rows["total_duration"] = [-10.0, -5.0]
    df_with_bad = pd.concat([df, bad_rows], ignore_index=True)

    X_train, X_val, X_test, y_train, y_val, y_test, feature_cols, _ = preprocess(df_with_bad)

    total_after = len(X_train) + len(X_val) + len(X_test)
    assert total_after == 20
    assert "main_service" not in feature_cols
    assert "subscriber_key" not in feature_cols


def test_save_artifacts_idempotent(tmp_path):
    df = _make_synthetic_df(20)
    X_train, _, _, y_train, _, _, feature_cols, scaler = preprocess(df)
    model, _ = train_model(X_train, y_train, {"n_estimators": 5, "max_depth": 3})

    config = {
        "artifacts": {
            "model_dir": str(tmp_path / "model_6.2"),
            "model_name": "best_model.pkl",
            "scaler_name": "scaler.pkl",
            "features_name": "features.json",
            "metrics_name": "metrics.json",
        }
    }
    metrics = {"test_auc": 0.9, "test_f1": 0.7}

    save_artifacts(model, scaler, feature_cols, metrics, config)
    save_artifacts(model, scaler, feature_cols, metrics, config)

    saved_files = sorted(p.name for p in (tmp_path / "model_6.2").iterdir())
    assert saved_files == ["best_model.pkl", "features.json", "metrics.json", "scaler.pkl"]


def test_data_schema():
    good_df = _make_synthetic_df(10)
    check_quality_gates(good_df)

    bad_df = good_df.copy()
    bad_df.loc[0, "total_duration"] = -1.0
    bad_df.loc[1, "churned"] = 5
    with pytest.raises(Exception):
        check_quality_gates(bad_df)