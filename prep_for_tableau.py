# prep_for_tableau.py
import os, re, math, json
import numpy as np
import pandas as pd
from sqlalchemy import create_engine

# ---- CONFIG (mirror your app)
DB_CONFIG = {
    "host": "localhost", "port": 5432, "database": "telco_db",
    "user": "postgres", "password": "83326874",
}
CHURN_DATA_TABLE = "cleaned_customers"
MODEL_PATH = "models/xgboost_model.pkl"

EXPORT_DIR = "exports"
os.makedirs(EXPORT_DIR, exist_ok=True)

def get_engine():
    url = f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@" \
          f"{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    return create_engine(url, pool_pre_ping=True)

def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    # churn
    if "churn" not in df.columns:
        for alt in ["Churn", "churn_yes", "churned"]:
            if alt in df.columns:
                df["churn"] = df[alt]; break
    if "churn" in df.columns:
        if df["churn"].dtype == object:
            df["churn"] = df["churn"].astype(str).str.strip().str.lower().map({"yes":1, "no":0}).fillna(df["churn"])
        df["churn"] = pd.to_numeric(df["churn"], errors="coerce").fillna(0).astype(int)
    # tenure
    if "tenure" in df.columns:
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
    # contract
    if "contract" not in df.columns:
        cand = [c for c in df.columns if c.lower().startswith("contract")]
        c1 = next((c for c in cand if "one" in c.lower() and "year" in c.lower()), None)
        c2 = next((c for c in cand if "two" in c.lower() and "year" in c.lower()), None)
        cm = next((c for c in cand if "month" in c.lower()), None)
        for c in [c1,c2,cm]:
            if c in df.columns: df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
        if any([c1,c2,cm]):
            df["contract"] = np.select(
                [(c2 in df.columns) & (df.get(c2,0)>=0.5),
                 (c1 in df.columns) & (df.get(c1,0)>=0.5),
                 (cm in df.columns) & (df.get(cm,0)>=0.5)],
                ["Two year","One year","Month-to-month"], default="Month-to-month")
        else:
            df["contract"] = "Month-to-month"
    return df

def tenure_bucket(x:int) -> str:
    if x < 12: return "0–12"
    if x < 24: return "12–24"
    if x < 36: return "24–36"
    if x < 48: return "36–48"
    if x < 60: return "48–60"
    return "60+"

print("Loading data...")
with get_engine().connect() as con:
    df = pd.read_sql(f'SELECT * FROM "{CHURN_DATA_TABLE}"', con)
df = normalize_schema(df)

# Choose a stable customer id
cid = next((c for c in ["customerid","customer_id","CustomerID","customerID"] if c in df.columns), None)
if cid is None:
    df["customer_id"] = np.arange(1, len(df)+1)
    cid = "customer_id"

# Optional: score model to get predicted probability
pred_prob = None
try:
    import joblib
    model = joblib.load(MODEL_PATH)
    # Align features
    trained = None
    try:
        booster = getattr(model, "get_booster", lambda: None)()
        trained = list(booster.feature_names) if booster and booster.feature_names else None
    except Exception:
        pass
    if trained is None:
        trained = getattr(model, "feature_names_in_", None)
        if trained is not None: trained = list(trained)
    if trained:
        X = df.reindex(columns=trained, fill_value=0)
        for c in X.columns: X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
        try:
            pred_prob = model.predict_proba(X)[:,1]
        except Exception:
            pred_prob = None
except Exception as e:
    pred_prob = None

# customers.csv (row-level)
out = df[[cid,"contract","tenure","monthlycharges","totalcharges","churn"]].copy()
out.rename(columns={cid:"customer_id","monthlycharges":"MonthlyCharges","totalcharges":"TotalCharges"}, inplace=True)
out["Tenure Bucket"] = out["tenure"].apply(tenure_bucket)
if pred_prob is not None:
    out["pred_prob"] = pred_prob
out.to_csv(os.path.join(EXPORT_DIR,"customers.csv"), index=False)
print("Exported customers.csv")

# segment_kpis.csv (contract x tenure bucket)
seg = out.groupby(["contract","Tenure Bucket"], as_index=False).agg(
    customers=("customer_id","count"),
    churn_rate=("churn", "mean"),
    avg_monthlycharges=("MonthlyCharges","mean"),
    revenue_at_risk_obs=("MonthlyCharges", lambda s: float((s*out.loc[s.index,"churn"]).sum()))
)
seg.to_csv(os.path.join(EXPORT_DIR,"segment_kpis.csv"), index=False)
print("Exported segment_kpis.csv")

# roi_baseline.csv (contract-level)
roi = out.groupby("contract", as_index=False).agg(
    customers=("customer_id","count"),
    churn_rate=("churn","mean"),
    avg_monthlycharges=("MonthlyCharges","mean")
)
roi.to_csv(os.path.join(EXPORT_DIR,"roi_baseline.csv"), index=False)
print("Exported roi_baseline.csv")

# feature_importance.csv (by contract) using permutation importance as fallback (fast)
rows = []
try:
    from sklearn.inspection import permutation_importance
    import joblib
    model = joblib.load(MODEL_PATH)
    # Feature alignment again
    trained = None
    try:
        booster = getattr(model, "get_booster", lambda: None)()
        trained = list(booster.feature_names) if booster and booster.feature_names else None
    except Exception:
        pass
    if trained is None:
        trained = getattr(model, "feature_names_in_", None)
        if trained is not None: trained = list(trained)
    feats = trained if trained else [c for c in out.columns if c not in ["customer_id","contract","Tenure Bucket","churn","MonthlyCharges","TotalCharges","pred_prob"]]
    for contract in ["Month-to-month","One year","Two year"]:
        sub_idx = out["contract"]==contract
        if sub_idx.sum() < 50: 
            continue
        Xc = df.loc[sub_idx, feats].copy()
        for c in Xc.columns: Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0.0)
        yc = out.loc[sub_idx,"churn"].astype(int).values
        pr = permutation_importance(model, Xc, yc, n_repeats=3, random_state=42, n_jobs=1)
        s = pd.Series(pr.importances_mean, index=feats).sort_values(ascending=False).head(20)
        for f,v in s.items():
            rows.append({"contract":contract,"feature":f,"importance":float(v)})
except Exception as e:
    # Fallback: global correlation-based proxy (still better than nothing)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c!="churn"]
    cor = df[num_cols + ["churn"]].corr(numeric_only=True)["churn"].abs().sort_values(ascending=False).head(20)
    for f,v in cor.items():
        if f == "churn": continue
        rows.append({"contract":"All","feature":f,"importance":float(v)})

pd.DataFrame(rows).to_csv(os.path.join(EXPORT_DIR,"feature_importance.csv"), index=False)
print("Exported feature_importance.csv")
print("Done.")
