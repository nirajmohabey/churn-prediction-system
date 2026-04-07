# SQL analysis

- `churn_sql_analysis.sql` — ad hoc queries for exploration.
- `run_sql_analysis.py` — runs a small set of aggregations and writes CSVs under `../exports/`.

## Requirements

- PostgreSQL with a `customers` table (raw churn labels as `Yes`/`No`).
- Credentials via environment variables: `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, `DB_PASS`.

## Run

```bash
python sql/run_sql_analysis.py
```

Exported metrics are **descriptive** (counts, rates, sums of `monthlycharges` among churned rows). They are not CLV, ROI, or causal impact unless you define those separately with finance-grade assumptions.
