# scripts/generate_shap_explainer.py
import os
import sys
import joblib
import pandas as pd
import numpy as np
import shap
from sqlalchemy import create_engine

# ---------- CONFIG ----------
DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "database": "telco_db",
    "user": "postgres",
    "password": "83326874"
}
MODEL_PATH = "models/xgboost_model.pkl"
EXPLAINER_PATH = "models/shap_explainer.pkl"
TABLE_NAME = "cleaned_customers"
# ----------------------------

def connect_db():
    uri = (
        f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    )
    return create_engine(uri)

def load_table(engine):
    print("Loading table", TABLE_NAME)
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME}", engine)
    print("Loaded dataframe shape:", df.shape)
    return df

def prepare_features(df):
    df = df.copy()
    # normalize column names
    df.columns = [c.lower() for c in df.columns]

    # drop identifier columns if present
    for id_col in ("customerid", "customer_id", "id"):
        if id_col in df.columns:
            df.drop(columns=[id_col], inplace=True, errors="ignore")

    # drop label if present
    if "churn" in df.columns:
        df = df.drop(columns=["churn"], errors="ignore")

    # Step 1: handle object and category columns
    obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    print("Object/category columns:", obj_cols)
    for c in obj_cols:
        # try numeric coercion first
        coerced = pd.to_numeric(df[c], errors="coerce")
        if coerced.notna().mean() > 0.9:
            df[c] = coerced
            print(f"Coerced '{c}' -> numeric (mostly numeric-like).")
        else:
            df[c] = pd.Categorical(df[c]).codes.astype("float64")
            df.loc[df[c] == -1, c] = np.nan
            print(f"Factorized '{c}' -> category codes.")

    # Step 2: handle boolean columns explicitly
    bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    print("Boolean columns:", bool_cols)
    for c in bool_cols:
        df[c] = df[c].astype(float)
        print(f"Converted bool '{c}' -> float (0/1).")

    # Step 3: handle any other remaining non-numeric columns
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        print("Remaining non-numeric columns to process:", non_numeric)
    for c in non_numeric:
        # final attempt: coerce to numeric
        coerced = pd.to_numeric(df[c], errors="coerce")
        if coerced.notna().any():
            df[c] = coerced
            print(f"Coerced remaining column '{c}' to numeric (partial).")
        else:
            # fallback: factorize
            df[c] = pd.Categorical(df[c]).codes.astype("float64")
            df.loc[df[c] == -1, c] = np.nan
            print(f"Factorized remaining column '{c}' to codes as fallback.")

    # Step 4: replace infinities and fill NaNs with median
    df = df.replace([np.inf, -np.inf], np.nan)
    for col in df.columns:
        if df[col].isna().any():
            med = df[col].median()
            if np.isnan(med):
                med = 0.0
            df[col].fillna(med, inplace=True)
            print(f"Filled NaNs in '{col}' with median {med:.4f}")

    # Final cast to numeric
    df = df.astype("float64")
    print("Final feature matrix shape:", df.shape)
    return df

def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at: {path}")
    print("Loading model from:", path)
    return joblib.load(path)

def build_explainer(model, X):
    try:
        print("Attempting to create shap.TreeExplainer(...)")
        explainer = shap.TreeExplainer(model, data=X, feature_perturbation="interventional")
        # quick smoke-test
        _ = explainer.shap_values(X.iloc[:10]) if hasattr(explainer, "shap_values") else explainer(X.iloc[:10])
        print("TreeExplainer created successfully.")
        return explainer
    except Exception as e:
        print("TreeExplainer failed:", repr(e))
        print("Falling back to shap.Explainer(...)")
        explainer = shap.Explainer(model, X)
        print("shap.Explainer created successfully.")
        return explainer

def save_explainer(explainer, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(explainer, path)
    print("Saved explainer to:", path)

def main():
    try:
        engine = connect_db()
        df = load_table(engine)
        X = prepare_features(df)
        model = load_model(MODEL_PATH)
        explainer = build_explainer(model, X)
        save_explainer(explainer, EXPLAINER_PATH)
        print("SHAP explainer generation completed successfully.")
    except Exception as ex:
        print("ERROR during SHAP explainer generation:", file=sys.stderr)
        print(repr(ex), file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
