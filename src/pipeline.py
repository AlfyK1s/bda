import functools
import json
import logging
import os
import time
from datetime import datetime, timezone

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa

EXCLUDE_COLS = [
    "subscriber_key",
    "churned",
    "last_call_dt",
    "first_call",
    "last_call",
    "main_node",
    "node_id",
    "main_category",
    "main_channel",
    "main_service",
    "main_tariff",
]

NON_NEGATIVE_COLS = [
    "total_duration",
    "avg_duration",
    "total_charge",
    "avg_charge",
    "total_calls",
    "roaming_share",
    "unique_nodes",
    "unique_regions",
    "ticket_count",
    "active_days",
    "calls_per_day",
    "charge_per_call",
    "duration_per_call",
]

SENTINEL_MINUS_ONE_COLS = [
    "total_bytes",
    "avg_bytes",
    "bytes_per_call",
]


def retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Декоратор повторных попыток с экспоненциальной задержкой."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            attempt = 1
            current_delay = delay
            while attempt <= max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    logging.warning(
                        "Попытка %d/%d для %s не удалась: %s",
                        attempt,
                        max_attempts,
                        func.__name__,
                        exc,
                    )
                    if attempt == max_attempts:
                        raise
                    time.sleep(current_delay)
                    current_delay *= backoff
                    attempt += 1

        return wrapper

    return decorator


def build_schema_for(df: pd.DataFrame) -> pa.DataFrameSchema:
    """Адаптивная pandera-схема под реальные колонки датафрейма."""
    columns = {
        "subscriber_key": pa.Column(str, nullable=False),
        "churned": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False),
    }

    for col in df.columns:
        if col in columns:
            continue
        if col in NON_NEGATIVE_COLS:
            columns[col] = pa.Column(checks=pa.Check.ge(0), nullable=True)
        elif col in SENTINEL_MINUS_ONE_COLS:
            columns[col] = pa.Column(checks=pa.Check.ge(-1), nullable=True)
        else:
            columns[col] = pa.Column(nullable=True)

    return pa.DataFrameSchema(columns, strict=False)


def check_quality_gates(df: pd.DataFrame, max_null_ratio: float = 0.05) -> None:
    """Валидация схемы и доли пропусков по ключевым колонкам."""
    schema = build_schema_for(df)
    try:
        schema.validate(df, lazy=True)
        logging.info("Quality gate: схема данных соответствует")
    except pa.errors.SchemaErrors as err:
        logging.error("Quality gate НЕ пройден:\n%s", err.failure_cases)
        raise

    for key_col in ("subscriber_key", "churned"):
        null_ratio = float(df[key_col].isna().mean())
        if null_ratio > max_null_ratio:
            raise ValueError(
                f"Доля пропусков в '{key_col}' = {null_ratio:.2%} превышает порог {max_null_ratio:.2%}"
            )
        logging.info("Quality gate: пропуски в '%s' = %.2f%%", key_col, null_ratio * 100)


@retry(max_attempts=3, delay=1.0, backoff=2.0)
def load_data_safe(data_path: str, churn_path: str) -> pd.DataFrame:
    """Безопасная загрузка и объединение признаков с целевой переменной."""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Файл не найден: {data_path}")
    if not os.path.exists(churn_path):
        raise FileNotFoundError(f"Файл не найден: {churn_path}")

    df_feat = pd.read_parquet(data_path)
    df_churn = pd.read_csv(churn_path)

    df_feat["subscriber_key"] = df_feat["subscriber_key"].astype(str)
    df_churn["subscriber_key"] = df_churn["subscriber_key"].astype(str)
    df_churn["churned"] = df_churn["churned"].astype(int)

    df_model = df_feat.merge(
        df_churn[["subscriber_key", "churned"]],
        on="subscriber_key",
        how="inner",
    )
    logging.info("Данные загружены: %d записей, %d колонок", len(df_model), df_model.shape[1])
    return df_model


def preprocess(df_model: pd.DataFrame, seed: int = 42, test_size: float = 0.4, val_size: float = 0.5):
    """Очистка отрицательных длительностей, разбиение 60/20/20 и масштабирование."""
    df_clean = df_model.copy()
    if "total_duration" in df_clean.columns:
        before = len(df_clean)
        df_clean = df_clean[df_clean["total_duration"].fillna(0) >= 0].copy()
        removed = before - len(df_clean)
        if removed:
            logging.warning("Удалено строк с отрицательным total_duration: %d", removed)
    for col in SENTINEL_MINUS_ONE_COLS:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].clip(lower=0)
            
    df_train, df_temp = train_test_split(
        df_clean, test_size=test_size, random_state=seed, stratify=df_clean["churned"]
    )
    df_val, df_test = train_test_split(
        df_temp, test_size=val_size, random_state=seed, stratify=df_temp["churned"]
    )

    candidate_cols = [c for c in df_train.columns if c not in EXCLUDE_COLS]
    feature_cols = df_train[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()

    for part in (df_train, df_val, df_test):
        part[feature_cols] = part[feature_cols].fillna(0)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(df_train[feature_cols])
    X_val = scaler.transform(df_val[feature_cols])
    X_test = scaler.transform(df_test[feature_cols])

    return (
        X_train,
        X_val,
        X_test,
        df_train["churned"].values,
        df_val["churned"].values,
        df_test["churned"].values,
        feature_cols,
        scaler,
    )


def train_model(X_train, y_train, params: dict):
    """Обучение RandomForestClassifier."""
    model = RandomForestClassifier(
        n_estimators=params.get("n_estimators", 100),
        max_depth=params.get("max_depth", 10),
        min_samples_split=params.get("min_samples_split", 10),
        min_samples_leaf=params.get("min_samples_leaf", 5),
        random_state=params.get("random_state", 42),
        class_weight=params.get("class_weight", "balanced"),
        n_jobs=-1,
    )
    start = time.time()
    model.fit(X_train, y_train)
    return model, time.time() - start


def evaluate(model, X_val, y_val, X_test, y_test) -> dict:
    """Расчёт метрик на валидации и тесте."""
    val_proba = model.predict_proba(X_val)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = model.predict(X_test)
    return {
        "val_auc": float(roc_auc_score(y_val, val_proba)),
        "test_auc": float(roc_auc_score(y_test, test_proba)),
        "test_f1": float(f1_score(y_test, test_pred)),
        "test_recall": float(recall_score(y_test, test_pred)),
        "test_precision": float(precision_score(y_test, test_pred, zero_division=0)),
    }


def save_artifacts(model, scaler, feature_cols: list, metrics: dict, config: dict) -> None:
    """Идемпотентное сохранение модели, скалера, списка фичей и метрик."""
    art = config["artifacts"]
    model_dir = art["model_dir"]
    os.makedirs(model_dir, exist_ok=True)

    for key in ("model_name", "scaler_name", "features_name", "metrics_name"):
        path = os.path.join(model_dir, art[key])
        if os.path.exists(path):
            os.remove(path)

    joblib.dump(model, os.path.join(model_dir, art["model_name"]))
    joblib.dump(scaler, os.path.join(model_dir, art["scaler_name"]))
    with open(os.path.join(model_dir, art["features_name"]), "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2, ensure_ascii=False)
    with open(os.path.join(model_dir, art["metrics_name"]), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logging.info("Артефакты сохранены в %s", model_dir)


def log_to_mlflow(config: dict, metrics: dict) -> None:
    """Логирование параметров, метрик и артефакта в MLflow (SQLite)."""
    mlflow_db = os.path.abspath(config["artifacts"].get("mlflow_db", "artifacts/mlflow.db"))
    os.makedirs(os.path.dirname(mlflow_db), exist_ok=True)

    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db}")
    mlflow.set_experiment("churn_6.2")

    metrics_file = os.path.join(
        config["artifacts"]["model_dir"], config["artifacts"]["metrics_name"]
    )
    with mlflow.start_run(run_name="rf_pipeline_6.2"):
        mlflow.log_params(config["model"])
        mlflow.log_param("seed", config["preprocessing"]["random_state"])
        mlflow.log_metrics(metrics)
        if os.path.exists(metrics_file):
            mlflow.log_artifact(metrics_file)

    logging.info("MLflow run записан в %s", mlflow_db)


@retry(max_attempts=3, delay=2.0, backoff=2.0)
def export_to_postgres(metrics: dict, y_test, test_proba, test_pred) -> None:
    """Запись метрик и прогнозов в PostgreSQL для BI (Metabase), если задан DB_HOST."""
    db_host = os.getenv("DB_HOST")
    if not db_host:
        logging.info("DB_HOST не задан — экспорт в PostgreSQL пропущен")
        return

    from sqlalchemy import create_engine

    db_port = os.getenv("DB_PORT", "5432")
    db_user = os.getenv("DB_USER", "postgres")
    db_pass = os.getenv("DB_PASSWORD", "example")
    db_name = os.getenv("DB_NAME", "churn_db")

    engine = create_engine(
        f"postgresql+psycopg2://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
    )
    run_ts = datetime.now(timezone.utc)

    df_metrics = pd.DataFrame([{"run_ts": run_ts, "model_name": "RandomForest", **metrics}])
    df_metrics.to_sql("model_metrics", engine, if_exists="append", index=False)

    df_preds = pd.DataFrame(
        {
            "run_ts": run_ts,
            "actual_churn": y_test.astype(int),
            "predicted_churn": test_pred.astype(int),
            "churn_proba": np.round(test_proba, 4),
            "risk_segment": pd.cut(
                test_proba,
                bins=[-0.01, 0.3, 0.7, 1.01],
                labels=["low", "medium", "high"],
            ).astype(str),
        }
    )
    df_preds.to_sql("churn_predictions", engine, if_exists="replace", index=False)
    logging.info("Метрики и %d прогнозов записаны в PostgreSQL (%s)", len(df_preds), db_host)


def run_pipeline_62(config_path: str = "src/config_6.2.json") -> dict:
    """Единая точка входа конвейера 6.2."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    log_file = config["artifacts"].get("log_file", "artifacts/pipeline_6.2.log")
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, config["logging"]["level"]),
        format=config["logging"]["format"],
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )

    df_model = load_data_safe(
        config["data"]["features_path"],
        config["data"]["churn_path"],
    )
    check_quality_gates(df_model)

    prep = config["preprocessing"]
    X_train, X_val, X_test, y_train, y_val, y_test, feature_cols, scaler = preprocess(
        df_model,
        seed=prep["random_state"],
        test_size=prep["test_size"],
        val_size=prep["val_size"],
    )

    model, train_time = train_model(X_train, y_train, config["model"])
    metrics = evaluate(model, X_val, y_val, X_test, y_test)
    metrics["train_time_sec"] = round(float(train_time), 2)
    metrics["n_features"] = len(feature_cols)

    save_artifacts(model, scaler, feature_cols, metrics, config)
    log_to_mlflow(config, metrics)
    export_to_postgres(
        metrics,
        y_test,
        model.predict_proba(X_test)[:, 1],
        model.predict(X_test),
    )

    logging.info(
        "Готово | Test ROC-AUC: %.4f | Test F1: %.4f | Recall: %.4f | Время: %.2f сек",
        metrics["test_auc"],
        metrics["test_f1"],
        metrics["test_recall"],
        metrics["train_time_sec"],
    )
    return metrics


if __name__ == "__main__":
    run_pipeline_62()