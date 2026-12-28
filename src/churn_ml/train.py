"""Split, fit preprocessing and models on training rows, evaluate once on held-out rows."""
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from churn_ml.monitoring import build_baseline
from churn_ml.preprocess import ID_COLUMNS, ChurnPreprocessor, extract_target

# Declared before evaluation. The held-out comparison is reported, never used to choose.
PRIMARY_MODEL = "xgboost"
OUT_OF_FOLD = "out_of_fold"
HELD_OUT = "held_out"


def split_raw(raw: pd.DataFrame, test_size: float, random_state: int):
    """Stratified split of raw rows. Runs before anything is fitted."""
    raw = raw.copy()
    raw.columns = raw.columns.str.lower()
    raw = raw.reset_index(drop=True)
    for col in ID_COLUMNS:
        if col in raw.columns and raw[col].duplicated().any():
            raise ValueError(f"Duplicate values in '{col}': one customer could land on both sides of the split.")
    y = extract_target(raw)
    return train_test_split(raw, y, test_size=test_size, random_state=random_state, stratify=y)


def make_estimators(random_state: int, xgb_params: dict) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, random_state=random_state)
        ),
        "xgboost": XGBClassifier(**xgb_params),
    }


def _ranking_metrics(y, proba) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
    }


def _score_table(raw: pd.DataFrame, y: pd.Series, proba: np.ndarray, source: str) -> pd.DataFrame:
    id_col = next((c for c in ID_COLUMNS if c in raw.columns), None)
    ids = raw[id_col].to_numpy() if id_col else raw.index.to_numpy()
    return pd.DataFrame(
        {"customerid": ids, "churn": y.to_numpy(), "p_churn": proba, "score_source": source}, index=raw.index
    )


def train_and_evaluate(
    raw: pd.DataFrame,
    models_dir: Path,
    artifacts_dir: Path,
    test_size: float,
    random_state: int,
    xgb_params: dict,
    cv_folds: int = 5,
) -> dict:
    """Return metrics plus the fitted preprocessor, models, scores and split features."""
    models_dir = Path(models_dir)
    artifacts_dir = Path(artifacts_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    raw_train, raw_test, y_train, y_test = split_raw(raw, test_size, random_state)

    preprocessor = ChurnPreprocessor().fit(raw_train)
    X_train = preprocessor.transform(raw_train)
    X_test = preprocessor.transform(raw_test)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    models, oof, test_proba, metrics_by_model = {}, {}, {}, {}
    for name, estimator in make_estimators(random_state, xgb_params).items():
        # Preprocessing is refitted inside each fold, so no row influences its own score.
        fold_pipeline = Pipeline([("prep", ChurnPreprocessor()), ("model", estimator)])
        oof[name] = cross_val_predict(fold_pipeline, raw_train, y_train, cv=cv, method="predict_proba")[:, 1]
        models[name] = estimator.fit(X_train, y_train)
        test_proba[name] = models[name].predict_proba(X_test)[:, 1]
        pred = (test_proba[name] >= 0.5).astype(int)
        metrics_by_model[name] = {
            "model": name,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "prevalence_test": float(y_test.mean()),
            **_ranking_metrics(y_test, test_proba[name]),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0),
            "threshold": 0.5,
            "cross_validation_on_training_rows": _ranking_metrics(y_train, oof[name]),
        }

    metrics = {
        "split": {
            "test_size": test_size,
            "random_state": random_state,
            "stratify": True,
            "preprocessing_fitted_on": "training rows",
            "cv_folds": cv_folds,
        },
        "primary_model": {"name": PRIMARY_MODEL, "chosen": "in advance, not from test results"},
        "features": list(X_train.columns),
        **metrics_by_model,
    }

    scores = pd.concat(
        [
            _score_table(raw_train, y_train, oof[PRIMARY_MODEL], OUT_OF_FOLD),
            _score_table(raw_test, y_test, test_proba[PRIMARY_MODEL], HELD_OUT),
        ]
    ).sort_index()

    fpr, tpr, _ = roc_curve(y_test, test_proba[PRIMARY_MODEL])
    (artifacts_dir / "roc_curve_xgb.json").write_text(
        json.dumps({"fpr": [float(x) for x in fpr], "tpr": [float(x) for x in tpr]}), encoding="utf-8"
    )
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    scores.to_csv(artifacts_dir / "scores.csv", index=False)
    baseline = build_baseline(raw_train, oof[PRIMARY_MODEL])
    (artifacts_dir / "drift_baseline.json").write_text(json.dumps(baseline, indent=2), encoding="utf-8")

    joblib.dump(preprocessor, models_dir / "preprocessor.pkl")
    joblib.dump(models["logistic_regression"], models_dir / "logistic_baseline.pkl")
    joblib.dump(models["xgboost"], models_dir / "xgboost_churn.pkl")

    print("\n=== Evaluation (held-out test set) ===")
    print("Preprocessing and models were fitted on training rows only.\n")
    for name, m in metrics_by_model.items():
        print(f"{name} - ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | Brier: {m['brier']:.4f}")
    print("\nXGBoost classification report (test):")
    print(classification_report(y_test, (test_proba[PRIMARY_MODEL] >= 0.5).astype(int), zero_division=0))

    return {
        "metrics": metrics,
        "preprocessor": preprocessor,
        "models": models,
        "scores": scores,
        "X_train": X_train,
        "X_test": X_test,
    }
