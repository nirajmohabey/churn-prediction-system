"""Train baseline + XGBoost, persist models and evaluation metrics."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


def _prepare_xy(df: pd.DataFrame):
    if "churn" not in df.columns:
        raise ValueError("Expected column 'churn' in processed data.")
    y = df["churn"].astype(int).values
    X = df.drop(columns=["churn"])
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X, y


def train_and_evaluate(
    df: pd.DataFrame,
    models_dir: Path,
    artifacts_dir: Path,
    test_size: float,
    random_state: int,
    xgb_params: dict,
) -> dict:
    models_dir = Path(models_dir)
    artifacts_dir = Path(artifacts_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    X, y = _prepare_xy(df)
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    lr = LogisticRegression(max_iter=2000, random_state=random_state)
    lr.fit(X_train, y_train)
    lr_proba = lr.predict_proba(X_test)[:, 1]

    xgb = XGBClassifier(**xgb_params)
    xgb.fit(X_train, y_train)
    xgb_proba = xgb.predict_proba(X_test)[:, 1]

    def eval_block(name: str, proba: np.ndarray) -> dict:
        pred = (proba >= 0.5).astype(int)
        rep = classification_report(y_test, pred, output_dict=True, zero_division=0)
        return {
            "model": name,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "prevalence_test": float(y_test.mean()),
            "roc_auc": float(roc_auc_score(y_test, proba)),
            "pr_auc": float(average_precision_score(y_test, proba)),
            "brier": float(brier_score_loss(y_test, proba)),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": rep,
            "threshold": 0.5,
        }

    metrics = {
        "split": {
            "test_size": test_size,
            "random_state": random_state,
            "stratify": True,
        },
        "features": feature_names,
        "logistic_regression": eval_block("logistic_regression", lr_proba),
        "xgboost": eval_block("xgboost", xgb_proba),
    }

    fpr, tpr, _ = roc_curve(y_test, xgb_proba)
    roc_path = artifacts_dir / "roc_curve_xgb.json"
    roc_path.write_text(
        json.dumps({"fpr": [float(x) for x in fpr], "tpr": [float(x) for x in tpr]}), encoding="utf-8"
    )

    metrics_path = artifacts_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    joblib.dump(lr, models_dir / "logistic_baseline.pkl")
    joblib.dump(xgb, models_dir / "xgboost_churn.pkl")

    print("\n=== Evaluation (held-out test set) ===")
    print("Metrics are computed on a stratified train/test split; they vary slightly with seed and split.\n")
    for key in ("logistic_regression", "xgboost"):
        m = metrics[key]
        print(f"{m['model']} - ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | Brier: {m['brier']:.4f}")
    print("\nXGBoost classification report (test):")
    print(classification_report(y_test, (xgb_proba >= 0.5).astype(int), zero_division=0))

    return metrics
