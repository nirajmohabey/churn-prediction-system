"""End-to-end pipeline stages: ingest → split → fit preprocessing and models → SHAP."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# Allow `python run_pipeline.py` from project root without installing the package
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import config as project_config  # noqa: E402

from churn_ml.ingestion import build_pg_url, load_raw_csv, load_raw_sqlalchemy  # noqa: E402
from churn_ml.preprocess import clean_raw, extract_target, save_eda_plots, write_processed  # noqa: E402
from churn_ml.shap_analysis import run_shap  # noqa: E402
from churn_ml.train import train_and_evaluate  # noqa: E402


def run_pipeline(*, source: str, skip_eda: bool, skip_shap: bool) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logger.info("Pipeline start (ingest -> preprocess -> train/eval -> optional SHAP)")

    raw_path = Path(project_config.DATA_RAW_CSV)
    processed_path = Path(project_config.DATA_PROCESSED_CSV)

    print("=== 1. Ingestion ===")
    logger.info("Step: ingestion (source=%s)", source)
    if source == "csv":
        if not raw_path.is_file():
            raise FileNotFoundError(f"Expected raw CSV not found: {raw_path}")
        df_raw = load_raw_csv(raw_path)
    elif source == "sql":
        if not project_config.DB_PASS:
            raise RuntimeError("CHURN_DB_PASSWORD or DB_PASS must be set for SQL ingestion.")
        url = build_pg_url(
            project_config.DB_HOST,
            project_config.DB_PORT,
            project_config.DB_NAME,
            project_config.DB_USER,
            project_config.DB_PASS,
        )
        df_raw = load_raw_sqlalchemy(url, project_config.DB_CUSTOMERS_TABLE)
    else:
        raise ValueError("source must be 'csv' or 'sql'")

    print(f"Loaded rows={len(df_raw)}, columns={len(df_raw.columns)}")
    if len(df_raw) > project_config.DATA_ROW_WARN_THRESHOLD:
        logger.warning(
            "Dataset has %s rows (threshold %s); memory use may be high.",
            len(df_raw),
            project_config.DATA_ROW_WARN_THRESHOLD,
        )

    print("=== 2. Exploratory plots ===")
    eda_dir = Path(project_config.EDA_DIR)
    if skip_eda:
        print("Skipped.")
    else:
        # Descriptive only. Nothing learned here reaches the model.
        save_eda_plots(clean_raw(df_raw).assign(churn=extract_target(df_raw)), eda_dir)
        print(f"EDA plots -> {eda_dir}")

    print("=== 3. Split, preprocess, train & evaluate ===")
    logger.info("Step: split, then fit preprocessing and models on training rows")
    result = train_and_evaluate(
        df_raw,
        models_dir=project_config.MODELS_DIR,
        artifacts_dir=project_config.ARTIFACTS_DIR,
        test_size=project_config.TEST_SIZE,
        random_state=project_config.RANDOM_STATE,
        xgb_params=project_config.XGB_PARAMS,
    )
    processed = result["preprocessor"].transform(df_raw)
    processed["churn"] = extract_target(df_raw)
    write_processed(processed, processed_path)
    print(f"Processed shape: {processed.shape} -> {processed_path}")

    if not skip_shap:
        print("=== 4. SHAP (global summary on a sample) ===")
        logger.info("Step: SHAP summary")
        xgb_path = Path(project_config.MODEL_XGB_PATH)
        if not xgb_path.is_file():
            raise FileNotFoundError(f"Expected trained XGBoost model not found: {xgb_path}")
        run_shap(
            result["X_train"],
            result["X_test"],
            model_path=project_config.MODEL_XGB_PATH,
            out_dir=project_config.SHAP_DIR,
            explainer_path=project_config.EXPLAINER_PATH,
            random_state=project_config.RANDOM_STATE,
        )
        print(f"SHAP plots -> {project_config.SHAP_DIR}")
        print(f"SHAP feature summary -> {project_config.FEATURE_SUMMARY_PATH}")

    print("\nPipeline complete.")
    logger.info("Pipeline finished successfully")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Churn ML pipeline (CSV or optional SQL).")
    p.add_argument("--source", choices=("csv", "sql"), default="csv", help="Where to load raw rows.")
    p.add_argument("--skip-eda", action="store_true", help="Skip saving EDA figures.")
    p.add_argument("--skip-shap", action="store_true", help="Skip SHAP plots (faster CI / dry runs).")
    args = p.parse_args(argv)
    run_pipeline(source=args.source, skip_eda=args.skip_eda, skip_shap=args.skip_shap)


if __name__ == "__main__":
    main()
