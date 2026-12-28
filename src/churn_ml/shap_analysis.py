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

from churn_ml.predict import align_to_model  # noqa: E402


def run_shap(
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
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
    X_background = align_to_model(model, X_background)
    X_explain = align_to_model(model, X_explain)

    # Background comes from training rows; the explained sample is held out.
    rng = np.random.default_rng(random_state)
    X_bg = X_background.iloc[rng.choice(len(X_background), size=min(cap_bg, len(X_background)), replace=False)]
    X_ex = X_explain.iloc[rng.choice(len(X_explain), size=min(cap_ex, len(X_explain)), replace=False)]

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
