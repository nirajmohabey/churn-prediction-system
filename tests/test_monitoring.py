import json

import numpy as np

import check_drift as cli
import config
from churn_ml.monitoring import build_baseline, check_drift


def scores_for(raw, seed=0):
    return np.random.default_rng(seed).beta(2, 5, len(raw))


def test_a_similar_sample_is_stable(full_raw):
    half = full_raw.sample(frac=0.5, random_state=3)
    rest = full_raw.drop(half.index)
    result = check_drift(build_baseline(half, scores_for(half)), rest, scores_for(rest, 1))
    assert result["status"] == "ok", result


def test_shifts_are_reported_on_the_right_feature(full_raw):
    baseline = build_baseline(full_raw, scores_for(full_raw))
    shifted = full_raw.assign(monthlycharges=full_raw["monthlycharges"] + 60)
    result = check_drift(baseline, shifted, scores_for(full_raw))
    assert result["features"]["monthlycharges"]["status"] == "alert"
    assert result["features"]["tenure"]["psi"] == 0
    assert next(iter(result["features"])) == "monthlycharges"


def test_unseen_category_missing_values_and_score_shift(full_raw):
    baseline = json.loads(json.dumps(build_baseline(full_raw, scores_for(full_raw))))
    changed = full_raw.assign(contract="Weekly", totalcharges=" ")
    result = check_drift(baseline, changed, scores_for(full_raw) * 0.1)
    assert result["features"]["contract"]["status"] == "alert"
    assert result["features"]["totalcharges"]["status"] == "alert"
    assert result["score"]["status"] == "alert"


def test_small_batches_are_flagged(full_raw):
    baseline = build_baseline(full_raw, scores_for(full_raw))
    assert check_drift(baseline, full_raw.head(20))["small_sample"] is True


def test_command_line_end_to_end(full_raw, tmp_path, monkeypatch, capsys):
    from churn_ml.train import train_and_evaluate

    models, artifacts = tmp_path / "models", tmp_path / "artifacts"
    train_and_evaluate(full_raw, models, artifacts, 0.2, 42, {"n_estimators": 20, "random_state": 0}, cv_folds=3)
    capsys.readouterr()
    monkeypatch.setattr(config, "DRIFT_BASELINE_PATH", artifacts / "drift_baseline.json")
    monkeypatch.setattr(config, "PREPROCESSOR_PATH", models / "preprocessor.pkl")
    monkeypatch.setattr(config, "MODEL_XGB_PATH", models / "xgboost_churn.pkl")

    same, new = tmp_path / "same.csv", tmp_path / "new.csv"
    full_raw.to_csv(same, index=False)
    full_raw.assign(contract="Weekly").to_csv(new, index=False)
    assert cli.main([str(same)]) == 0
    assert json.loads(capsys.readouterr().out)["score"]["status"] == "ok"
    assert cli.main([str(new)]) == 2
    assert "Weekly" in json.loads(capsys.readouterr().out)["note"]
