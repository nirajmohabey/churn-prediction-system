# Churn prediction system (case study)

This project scores customer churn from a CSV or SQL extract and exports a fitted model.

## Pipeline

- **End-to-end ML pipeline** from ingestion (CSV or optional SQL) through preprocessing, feature engineering, training, and artifact export.
- **Evaluation-driven modeling** with held-out metrics (ROC-AUC, PR-AUC, Brier, confusion matrix at a documented threshold), not single headline accuracy.
- **SHAP interpretability** for global feature attribution on tree models, with explicit limits on causal reading.
- **Business-aware decision framing** via user-supplied unit economics and scenario math—no fabricated ROI or revenue claims.
- **Reproducibility** via fixed split parameters, persisted `metrics.json`, versioned dependencies in `requirements.txt`, and a single CLI entry point.

Telecom-style subscription contexts use risk scores to prioritize retention effort; this repository implements that workflow with engineering discipline and conservative claims about what the data and model support.

## Problem

Subscription businesses need to rank accounts by churn risk using observable attributes. The system produces calibrated-enough probabilities for ranking and planning; evaluation and SHAP clarify **what the model uses**, not which levers **cause** churn.

## Data overview

- **Source**: public Telco Customer Churn CSV (binary churn, service and billing fields).
- **Location**: `data/raw/telco_churn.csv`.
- **Target**: `churn` as `1` / `0` after preprocessing.
- **Scope**: **Static snapshot**; no rolling or time-based validation unless you extend the pipeline.

## Project structure

```
churn-prediction-system/
├── config.py                 # Paths, seeds, optional DB settings
├── run_pipeline.py           # CLI entry: full train + SHAP
├── check_drift.py            # Compare a new CSV with the training baseline
├── refresh_dashboard_export.py
├── requirements.txt
├── tests/
├── data/
│   ├── raw/
│   └── processed/            # Generated features
├── src/churn_ml/
│   ├── ingestion.py
│   ├── preprocess.py
│   ├── train.py
│   ├── monitoring.py         # Drift baseline and checks
│   ├── shap_analysis.py
│   ├── predict.py
│   ├── decision_framing.py
│   └── pipeline.py
├── models/                   # Trained pickles (gitignored)
├── artifacts/                # metrics, ROC, SHAP, EDA
├── app/streamlit_app.py      # Lightweight interface (see below)
├── sql/
├── exports/
└── notebooks/
```

## Pipeline

1. **Ingestion** — CSV default; optional PostgreSQL when `DB_PASS` / `CHURN_DB_PASSWORD` is set.
2. **Split** — stratified train/test (`CHURN_TEST_SIZE`, default `0.2`), `random_state=42`. Raw rows are split before anything is learned from them.
3. **Training** — `ChurnPreprocessor` learns the total-charges median and category levels from training rows, then a scaled logistic baseline and **XGBoost** are fitted. The transformer is saved as `models/preprocessor.pkl` and reused for test rows, new customers and drift checks. Unknown categories and missing columns raise an error.
4. **Evaluation** — `artifacts/metrics.json` (held-out metrics plus 5-fold metrics on training rows), `artifacts/roc_curve_xgb.json`, and `artifacts/scores.csv`. Each row in `scores.csv` is out of sample: out-of-fold for training customers, held out for test customers.
5. **SHAP** — `TreeExplainer` on background + sample → `artifacts/shap/`, `artifacts/shap_feature_summary.csv`.

```bash
pip install -r requirements.txt
python run_pipeline.py
```

```bash
python run_pipeline.py --skip-eda
python run_pipeline.py --skip-shap
python run_pipeline.py --source sql   # requires DB_* env vars
```

Tests: `pip install pytest && python -m pytest -q`

Optional env: `CHURN_RAW_CSV`, `CHURN_PROCESSED_CSV`, `CHURN_RANDOM_STATE`, `CHURN_TEST_SIZE`, `CHURN_DB_*`, `DB_*`.

## Design Philosophy

This system intentionally avoids over-engineering.

* No distributed training or orchestration tools
* No complex MLOps pipelines
* No unnecessary infrastructure

Reason:

The dataset is small and static. The goal is to demonstrate:

* correct modeling workflow
* evaluation clarity
* interpretability
* decision framing

rather than simulating scale that does not exist.

This keeps the system:

* reproducible
* easy to reason about
* aligned with real problem constraints

## Model choice

**XGBoost (gradient-boosted trees)** is the primary model because it handles mixed signal nonlinearities and interactions among encoded categoricals and numerics without manual feature crosses, and it typically strong on ranking metrics (ROC-AUC / PR-AUC) on tabular churn-style data at moderate size.

**Logistic regression** is trained as a **transparent baseline**: linear in the engineered space, fast to fit, and easy to contrast with the tree model. Large gaps would suggest benefit from nonlinear structure; close metrics would suggest simpler deployment might suffice.

**Random forest** is a reasonable alternative (bagged trees, less aggressive boosting) but is not wired in this codebase; in practice it often sits between logistic regression and boosting on tabular tasks, with similar interpretability tooling (tree SHAP) at the cost of another hyperparameter surface.

**Tradeoffs**: boosting favors **predictive strength** and flexible decision boundaries; logistic regression favors **stability, speed, and direct coefficient reading** (on scaled or well-behaved inputs). Neither replaces product or experiment design for causal retention effects.

## Model and evaluation

- **Split**: stratified hold-out test (default 20%).
- **Metrics** (test set, probability-based):
  - **ROC-AUC**: separation of churn vs. non-churn across score cutoffs.
  - **PR-AUC** (average precision): useful under **class imbalance** when churn is rare.
  - **Brier score**: probability error (lower is better).
  - **Confusion matrix / classification report** at the **default threshold** (see below).
- **Held-out result for the bundled data** (1,409 customers, seed 42):

  | Model | ROC-AUC | PR-AUC | Brier |
  |---|---|---|---|
  | Logistic regression | 0.842 | 0.636 | 0.138 |
  | XGBoost (primary) | 0.841 | 0.653 | 0.137 |

  The two are close. XGBoost was the primary model before this comparison, and the test set does not choose between them.
- **Ground truth for numbers**: run the pipeline and read `artifacts/metrics.json`. Reported values are **dataset- and run-specific**, not universal benchmarks.

## Decision threshold

The pipeline records binary decisions at **threshold = 0.5** on `p(churn)` for convenience and comparability in `metrics.json`.

**Precision vs. recall**: lowering the threshold flags more positives (higher recall, often lower precision); raising it does the opposite. Churn use cases are **cost-asymmetric**: false negatives (missed churners) vs. false positives (unnecessary outreach) rarely share the same dollar weight.

**Business-driven thresholds**: with estimated cost of a missed churn and cost of a retention touch, you can scan the ROC/PR curve or a validation grid to pick a cutoff that approximates optimal Bayes risk—or use the model only to **rank** top-*k* accounts per campaign capacity. The system does not choose that threshold for you; it exposes probabilities and metrics at 0.5 as a reference point.

## SHAP insights

**Artifacts**: `artifacts/shap/shap_summary_bar.png`, `artifacts/shap/shap_summary_beeswarm.png`, `artifacts/shap_feature_summary.csv`.

### Interpreting SHAP outputs

- **What “top features” mean**: features with large mean |SHAP| are those the model leaned on most to move predictions away from the baseline expectation for the explained sample. Direction (positive vs. negative SHAP on the beeswarm) indicates whether a feature value pushed risk **up** or **down** in that instance.
- **Using them for decisions**: product and retention teams can **hypothesize** interventions (e.g., contract design, onboarding, payment experience) aligned with high-|SHAP| dimensions—then validate with **experiments**, operations data, or qualitative research. SHAP is a **debugging and prioritization** aid, not a proof that changing a field will change churn.
- **Not causal**: confounding is common (e.g., tenure and contract length co-move with lifecycle). High importance does not imply that manipulating that input in isolation will produce the same movement in real churn.

Patterns often seen on this dataset (illustrative, not guaranteed): longer **contract** and **tenure** associate with **lower** predicted risk in the model; some **service** and **payment** encodings associate with **higher** scores. Treat these as **model-internal associations** until validated externally.

## Failure cases

| Issue | Likely cause | Potential fix |
|--------|----------------|-----------------|
| **Misclassified “obvious” stayers or churners** | Model uses correlates, not rules; overlapping feature distributions; 0.5 threshold misaligned with costs | Cost-sensitive threshold or top-*k* ranking; segment-specific models; richer features (usage, support tickets) if available |
| **Weak signal in a segment** (e.g., sparse one-hot combinations) | Few training examples for that pattern; features not predictive in that slice | More data, hierarchical or pooled models, or abstain/low-confidence routing for small segments |
| **Over-reliance on contract/tenure in SHAP** | Strong legitimate predictors in a static table; collinearity with unobserved behavior | Add behavioral/temporal features; use SHAP to drive **questions**, not automatic policy |
| **Performance does not generalize to new cohorts** | Train/test split is random on one snapshot, not temporal; distribution shift after pricing or product changes | Time-based splits, backtesting, monitoring drift on inputs and labels |
| **Calibration feels wrong for operations** | Tree ensembles can be sharp or miscalibrated out of the box for some bins | Platt scaling / isotonic regression on a validation fold; report Brier and reliability diagrams |

## Business interpretation (no invented ROI)

- **Prioritization**: sort by `p(churn)` under capacity constraints.
- **Routing**: direct high-risk segments to retention plays; align with CRM experiments.
- **Monitoring**: `python check_drift.py new_customers.csv` compares inputs and scores with the training baseline using PSI (0.10 warn, 0.25 alert). These cutoffs are conventions. It does not measure accuracy, which needs observed outcomes.

**Illustrative scenarios**: (1) ranked outreach with a holdout control; (2) A/B tests on contract or payment journeys with model-based stratification; (3) operational pilots where SHAP highlights candidate friction dimensions.

The Streamlit **Decision framing** tab applies **your** margin and cost inputs to a simple identity; it does **not** infer financial impact from the model alone.

## Optional SQL workflow

```bash
set DB_PASS=your_password
python sql/run_sql_analysis.py
```

Outputs under `exports/`. See `sql/README.md`.

## Dashboard export

`exports/customers.csv` feeds the Tableau workbook. After a pipeline run, `python refresh_dashboard_export.py` replaces its `pred_prob` column with the out-of-sample scores. Earlier values were in-sample (ROC-AUC 0.954 against 0.841 on held-out customers). `tableau/Dashboard.twbx` still packages the earlier CSV, so repoint or refresh its data source in Tableau before using the predicted view. `exports/feature_importance.csv` came from an earlier analysis that is not in this repository.

## Lightweight interface for exploring model outputs

```bash
streamlit run app/streamlit_app.py
```

This is a **lightweight interface for exploring model outputs**: processed data, saved metrics, batch scores, SHAP artifacts, and the decision-framing tab. Run the pipeline first so `data/processed/`, `models/`, and `artifacts/` are populated.

## Limitations

- SHAP and importances are **non-causal**.
- **Single-snapshot** design; extend with temporal validation for production-grade claims.
- **Class imbalance** makes threshold choice business-specific; 0.5 is a documentation default only.
- Optional DB paths require secrets via environment variables—never commit credentials.

## License

Add a `LICENSE` file consistent with how you distribute this project.
