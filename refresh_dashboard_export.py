#!/usr/bin/env python3
"""Replace pred_prob in exports/customers.csv with the out-of-sample scores in artifacts/scores.csv.

Run after run_pipeline.py on the bundled CSV. Every other column is left as it was.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd  # noqa: E402

import config  # noqa: E402
from churn_ml.ingestion import load_raw_csv  # noqa: E402


def refresh(export: pd.DataFrame, raw: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Join scores onto the export.

    The export has its own row numbers in place of customer IDs, so rows are
    matched on contract, tenure, both charges and the churn label. Customers who
    are identical on all five are paired in file order.
    """
    if raw["customerid"].tolist() != scores["customerid"].tolist():
        raise ValueError("Scores were not produced from this raw file.")
    charges = pd.to_numeric(raw["totalcharges"], errors="coerce")
    source = pd.DataFrame(
        {
            "contract": raw["contract"],
            "tenure": raw["tenure"],
            "MonthlyCharges": raw["monthlycharges"],
            "TotalCharges": charges.fillna(charges.median()),  # how the export filled blanks
            "churn": scores["churn"],
        }
    )
    keys = list(source.columns)
    source["_n"] = source.groupby(keys).cumcount()
    source["p_churn"] = scores["p_churn"].to_numpy()
    target = export[keys].assign(_n=export.groupby(keys).cumcount())
    merged = target.merge(source, on=[*keys, "_n"], how="left", validate="one_to_one")
    if len(export) != len(raw) or merged["p_churn"].isna().any():
        raise ValueError("Export rows do not match the raw data and scores.")
    return export.assign(pred_prob=merged["p_churn"].to_numpy())


def main() -> None:
    path = ROOT / "exports" / "customers.csv"
    updated = refresh(pd.read_csv(path), load_raw_csv(config.DATA_RAW_CSV), pd.read_csv(config.SCORES_PATH))
    updated.to_csv(path, index=False)
    print(f"Updated pred_prob for {len(updated)} customers in {path}")


if __name__ == "__main__":
    main()
