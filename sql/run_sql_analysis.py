#!/usr/bin/env python3
"""
Run exploratory SQL against PostgreSQL and export CSV summaries.

Requires a `customers` table (raw telco-style schema: churn Yes/No, etc.).

Environment (same as optional pipeline SQL ingestion):
  DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASS
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import psycopg2

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config as project_config  # noqa: E402


def _db_config():
    return {
        "host": os.environ.get("DB_HOST", "localhost"),
        "port": int(os.environ.get("DB_PORT", "5432")),
        "database": os.environ.get("DB_NAME", "telco_db"),
        "user": os.environ.get("DB_USER", "postgres"),
        "password": os.environ.get("DB_PASS", ""),
    }


def get_connection():
    cfg = _db_config()
    if not cfg["password"]:
        raise RuntimeError("DB_PASS environment variable is required for SQL analysis.")
    last_err: Exception | None = None
    max_a = project_config.SQL_RETRY_MAX_ATTEMPTS
    delay = project_config.SQL_RETRY_DELAY_SEC
    for attempt in range(1, max_a + 1):
        try:
            return psycopg2.connect(**cfg)
        except Exception as e:
            last_err = e
            if attempt < max_a:
                print(f"DB connection attempt {attempt}/{max_a} failed: {e}. Retrying in {delay}s...")
                time.sleep(delay)
    assert last_err is not None
    raise last_err


def run_query(conn, query: str, description: str = ""):
    print(f"\n{'=' * 60}\n{description}\n{'=' * 60}")
    max_a = project_config.SQL_RETRY_MAX_ATTEMPTS
    delay = project_config.SQL_RETRY_DELAY_SEC
    for attempt in range(1, max_a + 1):
        try:
            df = pd.read_sql(query, conn)
            print(df.to_string(index=False))
            return df
        except Exception as e:
            # Postgres refuses every later query until the failed transaction is rolled back.
            conn.rollback()
            if attempt < max_a:
                print(f"Query attempt {attempt}/{max_a} failed: {e}. Retrying in {delay}s...")
                time.sleep(delay)
            else:
                print(f"Error running query: {e}")
                return None
    return None


def main() -> int:
    """Export every summary that works. Return the number of queries that failed."""
    root = Path(__file__).resolve().parents[1]
    export_dir = root / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)

    with get_connection() as conn:
        query1 = """
        SELECT COUNT(*) as total_customers,
               SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
               ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent
        FROM customers;
        """
        df1 = run_query(conn, query1, "Basic churn statistics")
        if df1 is not None:
            df1.to_csv(export_dir / "basic_churn_stats.csv", index=False)

        query2 = """
        SELECT contract,
               COUNT(*) AS total_customers,
               SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
               ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS churn_rate_percent,
               AVG(monthlycharges) as avg_monthly_charges
        FROM customers
        GROUP BY contract
        ORDER BY churn_rate_percent DESC;
        """
        df2 = run_query(conn, query2, "Churn by contract type")
        if df2 is not None:
            df2.to_csv(export_dir / "churn_by_contract.csv", index=False)

        query3 = """
        SELECT
            contract,
            COUNT(*) as total_customers,
            SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
            ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
            AVG(CASE WHEN churn = 'Yes' THEN monthlycharges END) as avg_monthlycharges_among_churned,
            SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) as sum_monthlycharges_among_churned
        FROM customers
        GROUP BY contract
        ORDER BY sum_monthlycharges_among_churned DESC;
        """
        df3 = run_query(conn, query3, "Observed monthly charges among churned (sum is descriptive, not CLV)")
        if df3 is not None:
            df3.to_csv(export_dir / "revenue_at_risk.csv", index=False)

        query4 = """
        WITH tenure_groups AS (
            SELECT
                CASE
                    WHEN tenure <= 12 THEN '0-12 months'
                    WHEN tenure <= 24 THEN '13-24 months'
                    WHEN tenure <= 36 THEN '25-36 months'
                    WHEN tenure <= 48 THEN '37-48 months'
                    WHEN tenure <= 60 THEN '49-60 months'
                    ELSE '60+ months'
                END as tenure_group,
                CASE
                    WHEN tenure <= 12 THEN 1
                    WHEN tenure <= 24 THEN 2
                    WHEN tenure <= 36 THEN 3
                    WHEN tenure <= 48 THEN 4
                    WHEN tenure <= 60 THEN 5
                    ELSE 6
                END as sort_order,
                churn,
                monthlycharges
            FROM customers
        )
        SELECT
            tenure_group,
            COUNT(*) as total_customers,
            SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
            ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate_percent,
            AVG(monthlycharges) as avg_monthly_charges
        FROM tenure_groups
        GROUP BY tenure_group, sort_order
        ORDER BY sort_order;
        """
        df4 = run_query(conn, query4, "Churn by tenure groups")
        if df4 is not None:
            df4.to_csv(export_dir / "churn_by_tenure.csv", index=False)

        query5 = """
        WITH summary_stats AS (
            SELECT
                COUNT(*) as total_customers,
                SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churned_customers,
                ROUND(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) as churn_rate,
                SUM(CASE WHEN churn = 'Yes' THEN monthlycharges ELSE 0 END) as monthly_sum_charges_churned
            FROM customers
        )
        SELECT
            'total_customers' as metric,
            total_customers::text as value
        FROM summary_stats
        UNION ALL
        SELECT
            'churned_customers' as metric,
            churned_customers::text as value
        FROM summary_stats
        UNION ALL
        SELECT
            'churn_rate_percent' as metric,
            churn_rate::text as value
        FROM summary_stats
        UNION ALL
        SELECT
            'sum_monthlycharges_churned' as metric,
            monthly_sum_charges_churned::text as value
        FROM summary_stats;
        """
        df5 = run_query(conn, query5, "Executive summary (descriptive)")
        if df5 is not None:
            df5.to_csv(export_dir / "executive_summary.csv", index=False)

    failed = sum(df is None for df in (df1, df2, df3, df4, df5))
    if failed:
        print(f"\n{failed} of 5 queries failed. Their files in {export_dir} were not updated.", file=sys.stderr)
    else:
        print(f"\nExports written to {export_dir}")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
