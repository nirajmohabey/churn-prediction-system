"""Input and score drift against the training rows, measured with PSI.

PSI below 0.1 is commonly read as stable, 0.1 to 0.25 as worth a look and above
0.25 as a clear shift. These are conventions, not significance tests, and small
batches are noisy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from churn_ml.preprocess import BINARY_MAPS, CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, clean_raw

WARN_PSI = 0.10
ALERT_PSI = 0.25
MIN_ROWS = 200
MISSING = "<missing>"
UNSEEN = "<unseen>"
_FLOOR = 1e-4


def _shares(labels: pd.Series, keys: list[str]) -> dict[str, float]:
    share = labels.value_counts(normalize=True)
    return {k: float(share.get(k, 0.0)) for k in keys}


def _bin(values: pd.Series, edges: list[float]) -> pd.Series:
    # Outer bins are open so values outside the training range are still counted.
    codes = np.searchsorted(edges, values.to_numpy(dtype=float), side="right").astype(str)
    return pd.Series(codes).where(values.notna().to_numpy(), MISSING)


def _numeric_profile(values: pd.Series, bins: int = 10) -> dict:
    values = values.astype(float)
    edges = np.unique(np.quantile(values.dropna(), np.linspace(0, 1, bins + 1)[1:-1])).tolist()
    keys = [str(i) for i in range(len(edges) + 1)] + [MISSING]
    return {"type": "numeric", "edges": edges, "shares": _shares(_bin(values, edges), keys)}


def _category_profile(values: pd.Series) -> dict:
    values = values.astype(str)
    return {"type": "category", "shares": _shares(values, sorted(values.unique()) + [UNSEEN])}


def _categories(clean: pd.DataFrame) -> dict[str, pd.Series]:
    return {c: clean[c] for c in list(BINARY_MAPS) + ["seniorcitizen"] + CATEGORICAL_COLUMNS}


def build_baseline(raw_train: pd.DataFrame, out_of_fold_scores: np.ndarray) -> dict:
    """Profile training inputs and out-of-fold scores.

    Out-of-fold scores are used because in-sample scores are sharper than
    anything the model will produce on new customers.
    """
    clean = clean_raw(raw_train)
    features = {c: _numeric_profile(clean[c]) for c in NUMERIC_COLUMNS if c != "seniorcitizen"}
    features.update({c: _category_profile(v) for c, v in _categories(clean).items()})
    return {
        "n_rows": int(len(clean)),
        "features": features,
        "score": _numeric_profile(pd.Series(out_of_fold_scores)),
    }


def _psi(expected: dict[str, float], actual: dict[str, float]) -> float:
    e = np.clip([expected[k] for k in expected], _FLOOR, None)
    a = np.clip([actual[k] for k in expected], _FLOOR, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _compare(profile: dict, values: pd.Series) -> dict:
    keys = list(profile["shares"])
    if profile["type"] == "numeric":
        labels = _bin(values.astype(float), profile["edges"])
    else:
        values = values.astype(str)
        labels = values.where(values.isin(keys), UNSEEN)
    psi = _psi(profile["shares"], _shares(labels, keys))
    status = "alert" if psi >= ALERT_PSI else "warn" if psi >= WARN_PSI else "ok"
    return {"psi": round(psi, 4), "status": status}


def check_drift(baseline: dict, raw: pd.DataFrame, scores: np.ndarray | None = None) -> dict:
    clean = clean_raw(raw)
    if clean.empty:
        raise ValueError("Drift check needs at least one row.")
    current = {c: clean[c] for c in NUMERIC_COLUMNS if c != "seniorcitizen"}
    current.update(_categories(clean))
    features = {c: _compare(p, current[c]) for c, p in baseline["features"].items()}
    result = {
        "n_rows": int(len(clean)),
        "small_sample": len(clean) < MIN_ROWS,
        "features": dict(sorted(features.items(), key=lambda kv: -kv[1]["psi"])),
        "score": None if scores is None else _compare(baseline["score"], pd.Series(scores)),
    }
    statuses = [f["status"] for f in features.values()] + ([result["score"]["status"]] if scores is not None else [])
    result["status"] = next((s for s in ("alert", "warn") if s in statuses), "ok")
    return result
