"""Batch scoring utilities aligned to the trained feature schema."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd


def align_to_model(model, X: pd.DataFrame) -> pd.DataFrame:
    names = None
    try:
        booster = model.get_booster()
        if booster is not None and booster.feature_names:
            names = list(booster.feature_names)
    except Exception:
        names = None
    if names is None:
        fin = getattr(model, "feature_names_in_", None)
        if fin is not None:
            names = list(fin)
    if not names:
        raise ValueError("Could not resolve model feature names.")
    out = pd.DataFrame({c: X[c] if c in X.columns else 0.0 for c in names})
    out = out.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.astype(np.float64)


def predict_proba_churn(model, X: pd.DataFrame) -> np.ndarray:
    Xm = align_to_model(model, X)
    return model.predict_proba(Xm)[:, 1]
