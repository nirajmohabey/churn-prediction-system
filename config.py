"""
Central configuration for paths, random seeds, and optional database ingestion.

Override paths via environment variables when needed (see below).
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# --- Data paths ---
DATA_RAW_CSV = Path(os.environ.get("CHURN_RAW_CSV", PROJECT_ROOT / "data" / "raw" / "telco_churn.csv"))
DATA_PROCESSED_CSV = Path(
    os.environ.get("CHURN_PROCESSED_CSV", PROJECT_ROOT / "data" / "processed" / "cleaned_features.csv")
)

# --- Artifacts ---
MODELS_DIR = Path(os.environ.get("CHURN_MODELS_DIR", PROJECT_ROOT / "models"))
ARTIFACTS_DIR = Path(os.environ.get("CHURN_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
SHAP_DIR = ARTIFACTS_DIR / "shap"
EDA_DIR = ARTIFACTS_DIR / "eda"

# --- Reproducibility ---
RANDOM_STATE = int(os.environ.get("CHURN_RANDOM_STATE", "42"))
TEST_SIZE = float(os.environ.get("CHURN_TEST_SIZE", "0.2"))

# --- Optional PostgreSQL (ingestion only) ---
DB_HOST = os.environ.get("CHURN_DB_HOST", os.environ.get("DB_HOST", "localhost"))
DB_PORT = int(os.environ.get("CHURN_DB_PORT", os.environ.get("DB_PORT", "5432")))
DB_NAME = os.environ.get("CHURN_DB_NAME", os.environ.get("DB_NAME", "telco_db"))
DB_USER = os.environ.get("CHURN_DB_USER", os.environ.get("DB_USER", "postgres"))
DB_PASS = os.environ.get("CHURN_DB_PASSWORD", os.environ.get("DB_PASS", ""))
DB_CUSTOMERS_TABLE = os.environ.get("CHURN_DB_TABLE", "customers")

# --- Training ---
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_STATE,
    "eval_metric": "logloss",
}

MODEL_XGB_PATH = MODELS_DIR / "xgboost_churn.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"
MODEL_LR_PATH = MODELS_DIR / "logistic_baseline.pkl"
EXPLAINER_PATH = MODELS_DIR / "shap_tree_explainer.pkl"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
SCORES_PATH = ARTIFACTS_DIR / "scores.csv"
DRIFT_BASELINE_PATH = ARTIFACTS_DIR / "drift_baseline.json"
FEATURE_SUMMARY_PATH = ARTIFACTS_DIR / "shap_feature_summary.csv"

# --- SHAP workload caps (limits CPU/memory; defaults >= built-in sample sizes so small datasets unchanged) ---
MAX_SHAP_BACKGROUND_SAMPLES = int(os.environ.get("CHURN_MAX_SHAP_BACKGROUND", "500"))
MAX_SHAP_EXPLAIN_SAMPLES = int(os.environ.get("CHURN_MAX_SHAP_EXPLAIN", "1000"))

# --- Data size advisory (loading behavior unchanged) ---
DATA_ROW_WARN_THRESHOLD = int(os.environ.get("CHURN_DATA_WARN_ROWS", "1000000"))

# --- SQL runner retries ---
SQL_RETRY_MAX_ATTEMPTS = int(os.environ.get("CHURN_SQL_RETRY_MAX", "3"))
SQL_RETRY_DELAY_SEC = float(os.environ.get("CHURN_SQL_RETRY_DELAY_SEC", "1.5"))
