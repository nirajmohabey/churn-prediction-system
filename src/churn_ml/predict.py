"""Batch scoring utilities aligned to the trained feature schema."""
from __future__ import annotations

import numpy as np
import pandas as pd


def align_to_model(model, X: pd.DataFrame) -> pd.DataFrame:
    """Order columns as the model expects. Missing or invalid inputs are errors, not zeros."""
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        raise ValueError("Could not resolve model feature names.")
    missing = [c for c in names if c not in X.columns]
    if missing:
        raise ValueError(f"Missing model features: {missing}")
    out = X[list(names)].astype(np.float64)
    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Model features contain missing or infinite values.")
    return out


def predict_proba_churn(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(align_to_model(model, X))[:, 1]


def predict_raw(preprocessor, model, raw: pd.DataFrame) -> np.ndarray:
    """Score raw customer rows with the transformer that was fitted for training."""
    return predict_proba_churn(model, preprocessor.transform(raw))
