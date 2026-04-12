"""
Minimal Streamlit UI: data summary, model scores from artifacts, SHAP outputs, decision framing.

Loads processed CSV + trained model from disk (no database required).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as project_config  # noqa: E402
from churn_ml.decision_framing import (  # noqa: E402
    expected_saved_accounts,
    net_vs_cost,
    value_if_prevented,
)
from churn_ml.predict import predict_proba_churn  # noqa: E402

st.set_page_config(page_title="Churn ML - review", layout="wide")
st.title("Churn prediction - review and planning")

processed_path = Path(project_config.DATA_PROCESSED_CSV)
model_path = Path(project_config.MODEL_XGB_PATH)
metrics_path = Path(project_config.METRICS_PATH)
shap_summary_csv = Path(project_config.FEATURE_SUMMARY_PATH)
shap_bar = Path(project_config.SHAP_DIR) / "shap_summary_bar.png"

if not processed_path.is_file():
    st.warning("Run `python run_pipeline.py` first to generate processed data and model artifacts.")
elif not model_path.is_file() or not metrics_path.is_file():
    st.warning(
        "Some pipeline outputs are missing. Run `python run_pipeline.py` to build the model and "
        "`artifacts/metrics.json`."
    )
elif not (shap_bar.is_file() and shap_summary_csv.is_file()):
    st.warning(
        "SHAP artifacts are missing. Run a full pipeline without `--skip-shap` to generate SHAP plots and "
        "`artifacts/shap_feature_summary.csv`."
    )


@st.cache_data(show_spinner=False)
def load_processed_df(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    return joblib.load(path)


tab_data, tab_scores, tab_plan = st.tabs(["Data & metrics", "Scores", "Decision framing"])

with tab_data:
    if not processed_path.is_file():
        st.error(f"Processed data not found: {processed_path}. Run `python run_pipeline.py` first.")
        st.stop()
    df = load_processed_df(processed_path)
    if "churn" not in df.columns:
        st.error("Expected a `churn` column in processed data.")
        st.stop()

    st.subheader("Sample and label prevalence")
    st.write(f"Rows: **{len(df)}** | Features (incl. label): **{df.shape[1]}**")
    prev = float(df["churn"].mean())
    st.metric("Churn rate (this file)", f"{prev:.2%}")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Test-set metrics (from pipeline)")
    if metrics_path.is_file():
        metrics = load_metrics(metrics_path)
        xgb = metrics.get("xgboost", {})
        st.markdown(
            "- **ROC-AUC**: ranks positives vs. negatives; insensitive to class balance in a useful way.\n"
            "- **PR-AUC**: precision–recall area; informative when positives (churners) are rare.\n"
            "- **Brier score**: mean squared error of predicted probabilities (lower is better)."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("ROC-AUC (XGB, test)", f"{xgb.get('roc_auc', float('nan')):.4f}")
        c2.metric("PR-AUC (XGB, test)", f"{xgb.get('pr_auc', float('nan')):.4f}")
        c3.metric("Brier (XGB, test)", f"{xgb.get('brier', float('nan')):.4f}")
        with st.expander("Full metrics JSON"):
            st.json(metrics)
    else:
        st.info("No metrics file yet. Run the pipeline to write `artifacts/metrics.json`.")

    st.subheader("SHAP global summary (association, not causality)")
    st.caption(
        "SHAP shows how the model uses features on average. High |SHAP| means strong influence on "
        "predictions in this dataset - not proof that changing a feature *causes* churn."
    )
    if shap_bar.is_file():
        st.image(str(shap_bar), use_container_width=True)
    else:
        st.info("Run the pipeline to generate `artifacts/shap/shap_summary_bar.png`.")
    if shap_summary_csv.is_file():
        top = pd.read_csv(shap_summary_csv).head(15)
        st.dataframe(top, use_container_width=True)

with tab_scores:
    if not model_path.is_file():
        st.error(f"Model not found: {model_path}. Train with `python run_pipeline.py`.")
        st.stop()
    model = load_model(model_path)
    df = load_processed_df(processed_path)
    feature_df = df.drop(columns=["churn"], errors="ignore")
    try:
        p = predict_proba_churn(model, feature_df)
    except Exception as e:
        st.exception(e)
        st.stop()
    out = df.copy()
    out["p_churn"] = p
    st.metric("Mean predicted probability", f"{float(np.mean(p)):.4f}")
    st.dataframe(
        out.sort_values("p_churn", ascending=False).head(50),
        use_container_width=True,
    )

with tab_plan:
    st.markdown(
        "### Retention scenario (you supply economics)\n"
        "Use **your** margin or CLV inputs. This app does not estimate revenue impact for you."
    )
    df = load_processed_df(processed_path)
    n = st.number_input("Segment size (accounts)", min_value=1, value=int(len(df)), step=1)
    churn_rate = st.slider(
        "Planning churn rate for segment (0–1)",
        min_value=0.0,
        max_value=1.0,
        value=float(df["churn"].mean()),
        step=0.01,
    )
    prevented = st.slider(
        "Assumed fraction of would-be churners retained (0–1)",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.01,
    )
    margin = st.number_input(
        "Your margin per account per month (currency units you define)",
        min_value=0.0,
        value=0.0,
        step=1.0,
        help="Example: contribution margin after variable cost - must come from finance, not this demo.",
    )
    months = st.number_input("Horizon (months)", min_value=1, value=1, step=1)
    cost = st.number_input("Fixed program cost (same currency as margin)", min_value=0.0, value=0.0, step=100.0)

    saved = expected_saved_accounts(n, churn_rate, prevented)
    gross = value_if_prevented(saved, margin, months=int(months))
    net = net_vs_cost(gross, cost)
    st.write(f"**Expected accounts retained (illustrative):** {saved:.2f}")
    st.write(f"**Gross value (margin × horizon × saved):** {gross:.2f}")
    st.write(f"**Net vs. fixed cost:** {net:.2f}")
