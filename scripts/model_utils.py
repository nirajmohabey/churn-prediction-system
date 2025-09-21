import numpy as np
import pandas as pd

def predict_record(model, record_df):
    """
    Predict churn for a single customer record.
    Returns:
        - predicted label (0 or 1)
        - churn probability (float)
    """
    proba = model.predict_proba(record_df)[0][1]
    prediction = int(proba > 0.5)
    return prediction, proba

def predict_batch(model, batch_df):
    """
    Predict churn for a batch of customer records.
    Adds `churn_pred` and `churn_proba` columns to the DataFrame.
    """
    probs = model.predict_proba(batch_df)[:, 1]
    preds = (probs > 0.5).astype(int)
    batch_df = batch_df.copy()
    batch_df["churn_pred"] = preds
    batch_df["churn_proba"] = probs
    return batch_df

def get_shap_explanation(explainer, input_df):
    """
    Generate SHAP values using the given explainer on input data.
    """
    return explainer(input_df)
