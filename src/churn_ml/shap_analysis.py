"""SHAP summaries for the trained tree model (association, not causality)."""
from __future__ import annotations

from pathlib import Path

import joblib

import config as project_config
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402


def run_shap(
    df: pd.DataFrame,
    model_path: Path,
    out_dir: Path,
    explainer_path: Path | None = None,
    background_size: int = 400,
    explain_size: int = 800,
    random_state: int = 42,
) -> pd.DataFrame:
    model_path = Path(model_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.is_file():
        raise FileNotFoundError(f"Expected trained model not found: {model_path}")

    cap_bg = min(background_size, project_config.MAX_SHAP_BACKGROUND_SAMPLES)
    cap_ex = min(explain_size, project_config.MAX_SHAP_EXPLAIN_SAMPLES)
    if cap_bg < background_size or cap_ex < explain_size:
        print(
            f"SHAP sample sizes capped to background={cap_bg}, explain={cap_ex} "
            f"(config MAX_SHAP_BACKGROUND={project_config.MAX_SHAP_BACKGROUND_SAMPLES}, "
            f"MAX_SHAP_EXPLAIN={project_config.MAX_SHAP_EXPLAIN_SAMPLES})."
        )

    model = joblib.load(model_path)
    if "churn" not in df.columns:
        raise ValueError("Expected churn column for alignment checks.")
    X = df.drop(columns=["churn"])
    X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = X.astype(np.float64)

    rng = np.random.default_rng(random_state)
    bg_n = min(cap_bg, len(X))
    ex_n = min(cap_ex, len(X))
    bg_idx = rng.choice(X.index, size=bg_n, replace=False)
    ex_idx = rng.choice(X.index, size=ex_n, replace=False)
    X_bg = X.loc[bg_idx]
    X_ex = X.loc[ex_idx]

    try:
        explainer = shap.TreeExplainer(model, data=X_bg, feature_perturbation="interventional")
    except (TypeError, ValueError):
        explainer = shap.TreeExplainer(model, data=X_bg)
    shap_vals = explainer(X_ex, check_additivity=False)

    values = np.asarray(shap_vals.values)
    if values.ndim == 3:
        values = values[:, :, 1]
    mean_abs = np.mean(np.abs(values), axis=0)
    summary = (
        pd.DataFrame({"feature": X_ex.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    summary_path = out_dir.parent / "shap_feature_summary.csv"
    summary.to_csv(summary_path, index=False)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(values, X_ex, plot_type="bar", show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 8))
    shap.summary_plot(values, X_ex, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(out_dir / "shap_summary_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    if explainer_path:
        joblib.dump(explainer, explainer_path)

    return summary
