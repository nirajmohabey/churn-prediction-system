import pandas as pd
from scipy.stats import ks_2samp
import json
import os

METRICS_PATH = "data/results/model_metrics.json"

def detect_drift(ref_df, new_df):
    """
    Perform KS test for numerical features between reference and current data.
    """
    drift_results = []
    numeric_cols = ref_df.select_dtypes(include='number').columns
    for col in numeric_cols:
        stat, pval = ks_2samp(ref_df[col], new_df[col])
        drift_results.append({
            "feature": col,
            "ks_statistic": round(stat, 4),
            "p_value": round(pval, 4),
            "drift_detected": pval < 0.05
        })
    return pd.DataFrame(drift_results)

def load_model_metrics():
    """
    Load evaluation metrics from file if present.
    """
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            return json.load(f)
    return {}
