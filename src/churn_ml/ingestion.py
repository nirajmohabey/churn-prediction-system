"""Load raw customer data from CSV (default) or optional PostgreSQL."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_raw_csv(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw data not found: {path}")
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower()
    return df


def load_raw_sqlalchemy(connection_url: str, table: str) -> pd.DataFrame:
    from sqlalchemy import create_engine

    engine = create_engine(connection_url)
    df = pd.read_sql(f'SELECT * FROM "{table}"', engine)
    df.columns = df.columns.str.lower()
    return df


def build_pg_url(host: str, port: int, database: str, user: str, password: str) -> str:
    from urllib.parse import quote_plus

    user_enc = quote_plus(user)
    pw_enc = quote_plus(password)
    return f"postgresql+psycopg2://{user_enc}:{pw_enc}@{host}:{port}/{database}"
