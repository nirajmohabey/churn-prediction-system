"""Held-out rows must not influence anything learned during training."""
import numpy as np
import pandas as pd
import pytest

from churn_ml.predict import predict_proba_churn, predict_raw
from churn_ml.preprocess import ChurnPreprocessor, extract_target
from churn_ml.train import HELD_OUT, OUT_OF_FOLD, PRIMARY_MODEL, split_raw, train_and_evaluate

PARAMS = {"n_estimators": 30, "max_depth": 3, "random_state": 42, "eval_metric": "logloss", "n_jobs": 1}


def run(raw, path):
    return train_and_evaluate(raw, path / "models", path / "artifacts", 0.2, 42, PARAMS, cv_folds=3)


def test_changing_held_out_rows_changes_nothing_learned(raw, tmp_path):
    _, test, _, _ = split_raw(raw, 0.2, 42)
    changed = raw.copy()
    changed.loc[test.index, "totalcharges"] = "999999"
    changed.loc[test.index, "monthlycharges"] = 5000.0
    changed.loc[test.index, "tenure"] = 71
    changed.loc[test.index, "contract"] = "Two year"

    a, b = run(raw, tmp_path / "a"), run(changed, tmp_path / "b")

    assert a["preprocessor"].totalcharges_median_ == b["preprocessor"].totalcharges_median_
    assert a["preprocessor"].categories_ == b["preprocessor"].categories_
    pd.testing.assert_frame_equal(a["X_train"], b["X_train"])
    assert a["metrics"]["primary_model"] == b["metrics"]["primary_model"]
    train_ids = a["scores"]["score_source"] == OUT_OF_FOLD
    pd.testing.assert_frame_equal(a["scores"][train_ids], b["scores"][train_ids])
    for name in a["models"]:
        np.testing.assert_array_equal(
            a["models"][name].predict_proba(a["X_train"]), b["models"][name].predict_proba(b["X_train"])
        )
    baselines = [(tmp_path / d / "artifacts" / "drift_baseline.json").read_text() for d in "ab"]
    assert baselines[0] == baselines[1]


def test_held_out_labels_do_not_change_the_model(raw, tmp_path, monkeypatch):
    a = run(raw, tmp_path / "a")

    def flipped_labels(*args):
        train, test, y_train, y_test = split_raw(*args)
        return train, test, y_train, 1 - y_test

    monkeypatch.setattr("churn_ml.train.split_raw", flipped_labels)
    b = run(raw, tmp_path / "b")
    assert a["metrics"][PRIMARY_MODEL]["roc_auc"] != b["metrics"][PRIMARY_MODEL]["roc_auc"]
    assert a["metrics"]["primary_model"] == b["metrics"]["primary_model"]
    np.testing.assert_array_equal(a["scores"]["p_churn"], b["scores"]["p_churn"])


def test_every_customer_has_one_out_of_sample_score(raw, tmp_path):
    result = run(raw, tmp_path)
    scores = result["scores"]
    assert list(scores["customerid"]) == list(raw["customerid"])
    assert set(scores["score_source"]) == {OUT_OF_FOLD, HELD_OUT}
    assert (scores["score_source"] == HELD_OUT).sum() == result["metrics"][PRIMARY_MODEL]["n_test"]
    in_sample = predict_proba_churn(result["models"][PRIMARY_MODEL], result["X_train"])
    assert not np.allclose(in_sample, scores.loc[result["X_train"].index, "p_churn"])


def test_saved_artifacts_reproduce_held_out_scores_from_raw_rows(raw, tmp_path):
    import joblib

    scores = run(raw, tmp_path)["scores"]
    held_out = scores[scores["score_source"] == HELD_OUT]
    prep = joblib.load(tmp_path / "models" / "preprocessor.pkl")
    model = joblib.load(tmp_path / "models" / "xgboost_churn.pkl")
    batch = predict_raw(prep, model, raw.loc[held_out.index].drop(columns="churn"))
    np.testing.assert_allclose(batch, held_out["p_churn"], rtol=1e-6)
    one = raw.loc[held_out.index[:1]].drop(columns="churn")
    np.testing.assert_allclose(predict_raw(prep, model, one), held_out["p_churn"].iloc[:1], rtol=1e-6)


def test_blank_total_charges_use_the_training_median(raw):
    train, test, _, _ = split_raw(raw, 0.2, 42)
    prep = ChurnPreprocessor().fit(train)
    row = test.head(1).assign(totalcharges=" ")
    expected = pd.to_numeric(train["totalcharges"], errors="coerce").median()
    assert prep.transform(row)["totalcharges"].item() == expected


@pytest.mark.parametrize("tenure,active", [(0, None), (12, None), (13, "1-2yr"), (72, "4-6yr"), (90, "4-6yr")])
def test_tenure_groups_cover_every_value(raw, tenure, active):
    prep = ChurnPreprocessor().fit(raw)
    row = prep.transform(raw.head(1).assign(tenure=tenure)).iloc[0]
    on = [c for c in row.index if c.startswith("tenuregroup_") and row[c] == 1]
    assert on == ([f"tenuregroup_{active}"] if active else [])


def test_bad_inputs_are_rejected_instead_of_zero_filled(raw):
    prep = ChurnPreprocessor().fit(raw)
    with pytest.raises(ValueError, match="not seen in training"):
        prep.transform(raw.head(1).assign(contract="Weekly"))
    with pytest.raises(ValueError, match="Missing required columns"):
        prep.transform(raw.drop(columns="contract"))
    with pytest.raises(ValueError, match="Unexpected values in 'partner'"):
        prep.transform(raw.head(1).assign(partner="maybe"))
    with pytest.raises(ValueError, match="tenure"):
        prep.transform(raw.head(1).assign(tenure=None))
    with pytest.raises(ValueError, match="Unexpected values in 'churn'"):
        extract_target(raw.assign(churn="?"))


def test_duplicate_customers_are_rejected(raw):
    with pytest.raises(ValueError, match="Duplicate"):
        split_raw(pd.concat([raw, raw.head(1)]), 0.2, 42)
