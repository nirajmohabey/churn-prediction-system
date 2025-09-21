# app.py
import os
import sys
import re
import traceback
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # safe backend (still used for SHAP internals if needed)
import streamlit as st
from sqlalchemy import create_engine
import plotly.express as px

# Domain utilities (ROI only in this UI)
from scripts.model_utils import predict_record  # noqa: F401
from scripts.roi_utils import calculate_roi

# ---- Streamlit MUST be first UI call
st.set_page_config(page_title="Dynamic Churn Prediction & Intelligence Dashboard",
                   layout="wide")  # no page icon, no emojis

# ===================== Config =====================
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "database": os.getenv("DB_NAME", "telco_db"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASS", "83326874"),
}
MODEL_PATH = os.getenv("MODEL_PATH", "models/xgboost_model.pkl")
CHURN_DATA_TABLE = os.getenv("CHURN_DATA_TABLE", "cleaned_customers")

# Hard-coded operational defaults (no visible controls)
PREVIEW_N = 200         # rows to preview in Overview table
SAFE_MODE = True        # lighter memory/perf mode
TOP_K_DEFAULT = 12      # top features to chart
PI_REPEATS_SAFE = 3
PI_REPEATS_FULL = 7
SHAP_ROWS_SAFE = 150
SHAP_ROWS_FULL = 400
SHAP_BG_SAFE = 200      # background rows for segment-local baseline
SHAP_BG_FULL = 600

# ===================== Helpers: schema normalization =====================
def _lower_map(cols): return {c.lower(): c for c in cols}

def _find_col_regex(cols, pattern):
    cmap = _lower_map(cols)
    for lc, orig in cmap.items():
        if re.fullmatch(pattern, lc):
            return orig
    return None

def _ensure_churn(df: pd.DataFrame) -> pd.DataFrame:
    if "churn" not in df.columns:
        for alt in ["Churn", "churn_yes", "churned"]:
            if alt in df.columns:
                df["churn"] = df[alt]
                break
    if "churn" in df.columns:
        if df["churn"].dtype == object:
            df["churn"] = (
                df["churn"].astype(str).str.strip().str.lower()
                .map({"yes": 1, "no": 0})
                .fillna(df["churn"])
            )
        df["churn"] = pd.to_numeric(df["churn"], errors="coerce").fillna(0).astype(int)
    return df

def _ensure_tenure(df: pd.DataFrame) -> pd.DataFrame:
    if "tenure" in df.columns:
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int)
        return df
    # build proxy tenure from tenuregroup_* one-hots (any case / delimiter)
    t12 = _find_col_regex(df.columns, r'tenuregroup[\s_\-]*1[\s_\-]*\-?[\s_\-]*2[\s_\-]*yr')
    t24 = _find_col_regex(df.columns, r'tenuregroup[\s_\-]*2[\s_\-]*\-?[\s_\-]*4[\s_\-]*yr')
    t46 = _find_col_regex(df.columns, r'tenuregroup[\s_\-]*4[\s_\-]*\-?[\s_\-]*6[\s_\-]*yr')
    if any([t12, t24, t46]):
        for col in [t12, t24, t46]:
            if col and col not in df.columns:
                df[col] = 0
        for col in [t12, t24, t46]:
            if col:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        def infer(row):
            if t46 and row.get(t46, 0) >= 0.5: return 60
            if t24 and row.get(t24, 0) >= 0.5: return 36
            if t12 and row.get(t12, 0) >= 0.5: return 18
            return 6
        df["tenure"] = df.apply(infer, axis=1).astype(int)
    return df

def _ensure_contract(df: pd.DataFrame) -> pd.DataFrame:
    if "contract" in df.columns:
        return df
    one_pat = r'contract[\s_\-]*one[\s_\-]*year'
    two_pat = r'contract[\s_\-]*two[\s_\-]*year'
    m2m_pat = r'contract[\s_\-]*month[\s_\-]*to[\s_\-]*month|contract[\s_\-]*month[\s_\-]*\-?[\s_\-]*month'
    c1 = _find_col_regex(df.columns, one_pat)
    c2 = _find_col_regex(df.columns, two_pat)
    cm = _find_col_regex(df.columns, m2m_pat)
    if not any([c1, c2, cm]):
        candidates = [c for c in df.columns if c.lower().startswith('contract')]
        c1 = next((c for c in candidates if 'one' in c.lower() and 'year' in c.lower()), c1)
        c2 = next((c for c in candidates if 'two' in c.lower() and 'year' in c.lower()), c2)
    for col in [c1, c2, cm]:
        if col and col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    if c1 or c2 or cm:
        df["contract"] = np.select(
            [
                (c2 in df.columns) & (df.get(c2, 0) >= 0.5),
                (c1 in df.columns) & (df.get(c1, 0) >= 0.5),
                (cm in df.columns) & (df.get(cm, 0) >= 0.5),
            ],
            ["Two year", "One year", "Month-to-month"],
            default="Month-to-month",
        )
    else:
        df["contract"] = "Month-to-month"
    return df

def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    df = _ensure_churn(df)
    df = _ensure_tenure(df)
    df = _ensure_contract(df)
    return df

# ===================== Cached resources/data =====================
@st.cache_resource(show_spinner=False)
def get_engine():
    url = f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}@" \
          f"{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}"
    return create_engine(url, pool_pre_ping=True)

@st.cache_data(show_spinner=False)
def load_data(limit: int | None = None) -> pd.DataFrame:
    q = f'SELECT * FROM "{CHURN_DATA_TABLE}"'
    if limit and limit > 0:
        q += f" LIMIT {int(limit)}"
    with get_engine().connect() as con:
        df = pd.read_sql(q, con)
    return normalize_schema(df)

@st.cache_resource(show_spinner=False)
def load_model():
    import joblib
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"MODEL_PATH not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

# ===================== Safe getters =====================
def get_df(limit=None):
    try:
        return load_data(limit)
    except Exception as e:
        st.error("Failed to load data table.")
        st.exception(e)
        return pd.DataFrame()

def get_model_safe():
    try:
        return load_model()
    except Exception as e:
        st.error("Failed to load model.")
        st.exception(e)
        return None

# ===================== Feature alignment & importance utils =====================
def model_feature_importance(model, feature_names):
    """Return Series of builtin importances if available & aligned."""
    fi = getattr(model, "feature_importances_", None)
    if fi is None or len(fi) != len(feature_names):
        return None
    return pd.Series(fi, index=feature_names).sort_values(ascending=False)

def get_aligned_features(model, df: pd.DataFrame):
    """
    Align DataFrame columns to the model's trained feature names.
    Uses XGBoost booster.feature_names or sklearn feature_names_in_.
    Returns (X_aligned, feature_list). If no overlap, returns (None, []).
    """
    trained_feats = None
    # Try XGBoost booster first
    try:
        booster = getattr(model, "get_booster", lambda: None)()
        if booster is not None and hasattr(booster, "feature_names"):
            trained_feats = list(booster.feature_names) if booster.feature_names else None
    except Exception:
        trained_feats = None
    # Fallback to sklearn attribute
    if trained_feats is None:
        trained_feats = getattr(model, "feature_names_in_", None)
        if trained_feats is not None:
            trained_feats = list(trained_feats)

    if trained_feats:
        common = [f for f in trained_feats if f in df.columns]
        if not common:
            return None, []
        X = df[common].copy()
        for c in X.columns:
            X[c] = pd.to_numeric(X[c], errors="coerce")
        X = X.fillna(0.0).astype("float64")
        return X, common

    # Last resort: numeric-only overlap
    numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() != "churn"]
    if not numeric:
        return None, []
    X = df[numeric].apply(pd.to_numeric, errors="coerce").fillna(0.0).astype("float64")
    return X, numeric

# Cache permutation importance; model is unhashable, so underscore param name.
@st.cache_data(show_spinner=False)
def permutation_importance_cached(_model, X: pd.DataFrame, y: pd.Series, n_repeats=5, random_state=42):
    from sklearn.inspection import permutation_importance
    Xc = X.copy()
    yc = y.copy()
    result = permutation_importance(_model, Xc, yc, n_repeats=n_repeats, random_state=random_state, n_jobs=1)
    s = pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)
    return s, result.importances_std

# ===================== Plot helper (interactive Plotly) =====================
def _plot_barh_interactive(top_series: pd.Series, x_label: str):
    """
    Render an interactive horizontal bar chart (Plotly) with hover tooltips.
    """
    if top_series is None or top_series.empty:
        st.info("Nothing to plot.")
        return

    # Reverse so largest is at the top
    data = top_series.head(TOP_K_DEFAULT)
    dfp = pd.DataFrame({"feature": data.index, "importance": data.values}).iloc[::-1]

    fig = px.bar(
        dfp, x="importance", y="feature", orientation="h",
        labels={"importance": x_label, "feature": ""},
        title=None
    )
    fig.update_traces(
        hovertemplate="<b>%{y}</b><br>" + x_label + ": %{x:.4f}<extra></extra>",
        marker_line_width=0.5
    )
    # Room for long feature names; dynamic height based on bar count
    fig.update_layout(
        margin=dict(l=140, r=30, t=8, b=50),
        height=max(320, 30 * len(dfp) + 120),
        bargap=0.25,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ===================== SHAP (segment-local baseline, crash-proof) =====================
def try_shap_summary_segment(model, X: pd.DataFrame) -> bool:
    """
    SHAP summary using a segment-local background; renders as an interactive
    Plotly bar chart of mean(|SHAP|).
    Returns True on success, False on any failure.
    """
    max_rows = SHAP_ROWS_SAFE if SAFE_MODE else SHAP_ROWS_FULL
    max_bg   = SHAP_BG_SAFE   if SAFE_MODE else SHAP_BG_FULL

    if X is None or len(X) == 0:
        return False

    # Sample rows to explain + segment-local background
    X_exp = X.sample(n=min(max_rows, len(X)), random_state=42)
    bg    = X.sample(n=min(max_bg,   len(X)), random_state=0)

    try:
        import shap  # lazy import
        # Generic explainer with background; for trees it uses TreeExplainer internally.
        explainer = shap.Explainer(model, bg)
        sv = explainer(X_exp, check_additivity=False)

        # Compute mean(|SHAP|) robustly across SHAP versions
        if hasattr(sv, "values"):
            vals = np.atleast_2d(sv.values)
        else:
            vals = np.atleast_2d(sv)

        imp = pd.Series(np.nanmean(np.abs(vals), axis=0), index=X_exp.columns).sort_values(ascending=False)
        _plot_barh_interactive(imp, "mean(|SHAP value|)")
        return True

    except Exception as e:
        st.info(f"SHAP unavailable or failed; falling back. Reason: {e}")
        return False

# ===================== UI (Overview + ROI only) =====================
st.title("Dynamic Churn Prediction & Intelligence Dashboard")
tabs = st.tabs(["Overview", "ROI Simulator"])

# --------------------- Overview ---------------------
with tabs[0]:
    st.subheader("Customer Churn Overview")
    df = get_df(PREVIEW_N if PREVIEW_N > 0 else None)
    if df.empty:
        st.stop()

    need = {"contract", "tenure", "churn"}
    if not need.issubset(df.columns):
        st.error("Dataset must include 'contract', 'tenure', and 'churn' (or reconstructable one-hots).")
        st.dataframe(df.head())
        st.stop()

    # Filters (these DO change the SHAP subset & background)
    contracts = sorted(df["contract"].astype(str).dropna().unique().tolist())
    contract_filter = st.multiselect("Contract Type", contracts, default=contracts)
    t_min, t_max = int(df["tenure"].min()), int(df["tenure"].max())
    tenure_sel = st.slider("Tenure Range (months)", t_min, t_max, (t_min, t_max))

    mask = (df["contract"].isin(contract_filter)) & (df["tenure"].between(*tenure_sel))
    filtered = df[mask]
    total = len(filtered)
    churned = int((filtered["churn"] == 1).sum())
    st.metric("Total Customers", total)
    st.metric("Churned", churned)
    st.metric("Churn Rate", f"{(churned / total) if total else 0:.2%}")
    st.dataframe(filtered.sample(min(5, total)) if total else filtered)

    # -------- Explainability (SHAP-first with SEGMENT-LOCAL baseline) --------
    st.markdown("### Explainability (segment-based)")
    model = get_model_safe()
    if model is None or filtered.empty:
        st.info("Model or data unavailable for explainability.")
    else:
        # Align to trained features and drop target
        feature_df = filtered.drop(columns=[c for c in ["churn"] if c in filtered.columns])
        X_all, feature_names = get_aligned_features(model, feature_df)
        if not feature_names:
            st.warning("No overlapping features between dataset and trained model. Explainability skipped.")
        else:
            # 1) SHAP using segment-local background (reveals segment differences)
            shap_ok = try_shap_summary_segment(model, X_all)
            if not shap_ok:
                # 2) Fallback: permutation importance on the same filtered subset
                try:
                    n_repeats = PI_REPEATS_SAFE if SAFE_MODE else PI_REPEATS_FULL
                    max_rows = SHAP_ROWS_SAFE if SAFE_MODE else SHAP_ROWS_FULL
                    if len(X_all) > max_rows:
                        samp_idx = X_all.sample(n=max_rows, random_state=42).index
                        X_pi = X_all.loc[samp_idx]
                        y_pi = filtered.loc[samp_idx, "churn"].astype(int)
                    else:
                        X_pi = X_all
                        y_pi = filtered["churn"].astype(int)

                    with st.spinner(f"Computing permutation importance on {len(X_pi)} rows…"):
                        s_perm, std_perm = permutation_importance_cached(model, X_pi, y_pi, n_repeats=n_repeats)

                    _plot_barh_interactive(s_perm, "Permutation importance")
                except Exception as e:
                    # 3) Final fallback: model importances (if aligned)
                    s_model = model_feature_importance(model, list(X_all.columns))
                    if s_model is not None:
                        _plot_barh_interactive(s_model, "Model feature importances")
                    else:
                        st.warning("Explainability unavailable: SHAP and permutation importance both failed.")
                        st.exception(e)

# --------------------- ROI Simulator ---------------------
with tabs[1]:
    st.subheader("ROI Simulator")
    df = get_df()
    if df.empty:
        st.stop()

    segs = sorted(df["contract"].dropna().astype(str).unique().tolist()) if "contract" in df.columns \
        else ["Month-to-month", "One year", "Two year"]
    seg_contract = st.selectbox("Target Segment", segs)
    campaign_cost = st.number_input("Campaign Cost ($)", value=10000, step=500)
    expected_reduction_pct = st.slider("Expected Churn Reduction (%)", 1, 50, 10)

    try:
        roi_result = calculate_roi(df, seg_contract, expected_reduction_pct, campaign_cost)
        st.write(f"Customers Targeted: {roi_result.get('customers', '—')}")
        st.write(f"Monthly Revenue Recovered: ${roi_result.get('savings', 0):,.2f}")
        st.write(f"ROI: {roi_result.get('roi', 0):.2f}")
    except Exception as e:
        st.warning("ROI simulation unavailable.")
        st.exception(e)

# --------------------- Safety net ---------------------
if __name__ == "__main__":
    try:
        pass
    except Exception as e:
        st.error("An unhandled error occurred at the top level.")
        st.exception(e)
        traceback.print_exc(file=sys.stderr)
