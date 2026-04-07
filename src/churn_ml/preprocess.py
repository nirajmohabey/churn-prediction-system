"""Cleaning, encoding, and feature engineering for the telco churn schema."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.lower()

    if "totalcharges" in df.columns:
        df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")
        df["totalcharges"] = df["totalcharges"].fillna(df["totalcharges"].median())

    id_cols = [c for c in ("customerid", "customer_id", "id") if c in df.columns]
    df = df.drop(columns=id_cols, errors="ignore")

    binary_cols = ["partner", "dependents", "phoneservice", "paperlessbilling", "churn"]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].map({"Yes": 1, "No": 0})

    if "gender" in df.columns:
        df["gender"] = df["gender"].map({"Female": 0, "Male": 1})
        df = df.rename(columns={"gender": "gender_male"})

    if "tenure" in df.columns:
        df["tenuregroup"] = pd.cut(
            df["tenure"],
            bins=[0, 12, 24, 48, 72],
            labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"],
        )

    categorical_cols = [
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
        "tenuregroup",
    ]
    present = [c for c in categorical_cols if c in df.columns]
    if present:
        df = pd.get_dummies(df, columns=present, drop_first=True)

    return df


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
