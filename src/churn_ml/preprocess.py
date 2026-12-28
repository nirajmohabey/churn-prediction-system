"""Cleaning, encoding, and feature engineering for the telco churn schema.

Cleaning is row-wise and learns nothing. Everything learned from data (the
total-charges median, category levels and column order) lives in
``ChurnPreprocessor``, which must be fitted on training rows only.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402

ID_COLUMNS = ("customerid", "customer_id", "id")
TARGET = "churn"

NUMERIC_COLUMNS = ["seniorcitizen", "tenure", "monthlycharges", "totalcharges"]
BINARY_MAPS = {
    "gender": {"Female": 0, "Male": 1},
    "partner": {"Yes": 1, "No": 0},
    "dependents": {"Yes": 1, "No": 0},
    "phoneservice": {"Yes": 1, "No": 0},
    "paperlessbilling": {"Yes": 1, "No": 0},
}
CATEGORICAL_COLUMNS = [
    "multiplelines",
    "internetservice",
    "onlinesecurity",
    "onlinebackup",
    "deviceprotection",
    "techsupport",
    "streamingtv",
    "streamingmovies",
    "contract",
    "paymentmethod",
]
TENURE_LABELS = ["0-1yr", "1-2yr", "2-4yr", "4-6yr"]
# Tenure 0 belongs to the first group and anything past 48 months to the last.
TENURE_BINS = [-np.inf, 12, 24, 48, np.inf]
FEATURE_COLUMNS = NUMERIC_COLUMNS + list(BINARY_MAPS) + CATEGORICAL_COLUMNS
# Order of the untransformed features in the model input.
PASSTHROUGH_ORDER = [
    "gender",
    "seniorcitizen",
    "partner",
    "dependents",
    "tenure",
    "phoneservice",
    "paperlessbilling",
    "monthlycharges",
    "totalcharges",
]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise cleaning only. Safe to run before splitting."""
    df = df.copy()
    df.columns = df.columns.str.lower()
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in NUMERIC_COLUMNS:
        parsed = pd.to_numeric(df[col], errors="coerce").astype("float64")
        parsed = parsed.replace([np.inf, -np.inf], np.nan)
        # Only total charges is legitimately blank (customers in month zero).
        if col != "totalcharges" and parsed.isna().any():
            raise ValueError(f"Column '{col}' has {int(parsed.isna().sum())} missing or non-numeric values.")
        df[col] = parsed

    for col, mapping in BINARY_MAPS.items():
        df[col] = _map_binary(df[col], mapping, col)

    for col in CATEGORICAL_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"Column '{col}' has {int(df[col].isna().sum())} missing values.")
        df[col] = df[col].astype(str)
    return df


def _map_binary(values: pd.Series, mapping: dict, name: str) -> pd.Series:
    mapped = values.map(mapping)
    if mapped.isna().any():
        bad = sorted({str(v) for v in values[mapped.isna()].unique()})
        raise ValueError(f"Unexpected values in '{name}': {bad[:5]}. Expected {sorted(mapping)}.")
    return mapped.astype("int64")


def extract_target(df: pd.DataFrame) -> pd.Series:
    columns = {c.lower(): c for c in df.columns}
    if TARGET not in columns:
        raise ValueError("Expected a 'churn' column.")
    return _map_binary(df[columns[TARGET]], {"Yes": 1, "No": 0}, TARGET)


class ChurnPreprocessor(BaseEstimator, TransformerMixin):
    """Turn raw customer rows into model features using training statistics only."""

    def fit(self, X: pd.DataFrame, y=None) -> "ChurnPreprocessor":
        clean = clean_raw(X)
        median = clean["totalcharges"].median()
        if pd.isna(median):
            raise ValueError("Cannot learn a total-charges median: every training value is missing.")
        self.totalcharges_median_ = float(median)
        self.categories_ = {c: sorted(clean[c].unique()) for c in CATEGORICAL_COLUMNS}
        self.categories_["tenuregroup"] = list(TENURE_LABELS)
        self.feature_names_ = list(self._encode(clean).columns)
        self.n_features_in_ = len(FEATURE_COLUMNS)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "feature_names_")
        return self._encode(clean_raw(X))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, "feature_names_")
        return np.asarray(self.feature_names_, dtype=object)

    def _encode(self, clean: pd.DataFrame) -> pd.DataFrame:
        out = clean[PASSTHROUGH_ORDER].copy()
        out["totalcharges"] = out["totalcharges"].fillna(self.totalcharges_median_)
        out = out.rename(columns={"gender": "gender_male"})
        clean = clean.assign(
            tenuregroup=pd.cut(clean["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS).astype(str)
        )
        dummies = {}
        for col, levels in self.categories_.items():
            unknown = sorted(set(clean[col].unique()) - set(levels))
            if unknown:
                # The first level is the all-zero reference, so an unseen level
                # would otherwise be scored as if it were that reference.
                raise ValueError(f"Column '{col}' has categories not seen in training: {unknown}")
            for level in levels[1:]:
                dummies[f"{col}_{level}"] = (clean[col] == level).astype("float64")
        return pd.concat([out, pd.DataFrame(dummies, index=clean.index)], axis=1).astype("float64")


def save_eda_plots(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if "churn" in df.columns:
        fig, ax = plt.subplots(figsize=(5, 4))
        df["churn"].value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_title("Churn distribution (0=stay, 1=churn)")
        ax.set_xlabel("churn")
        fig.tight_layout()
        fig.savefig(out_dir / "churn_distribution.png")
        plt.close(fig)

    if "churn" in df.columns and "monthlycharges" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        for label, g in df.groupby("churn"):
            g["monthlycharges"].plot(kind="kde", ax=ax, label=f"churn={label}")
        ax.set_title("Monthly charges by churn")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "monthlycharges_by_churn_kde.png")
        plt.close(fig)

    if "churn" in df.columns and "tenure" in df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        df.boxplot(column="tenure", by="churn", ax=ax)
        ax.set_title("Tenure vs churn")
        plt.suptitle("")
        fig.tight_layout()
        fig.savefig(out_dir / "tenure_vs_churn.png")
        plt.close(fig)


def write_processed(df: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
