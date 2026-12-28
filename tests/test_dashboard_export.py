from pathlib import Path

import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from refresh_dashboard_export import refresh

EXPORT = Path(__file__).resolve().parents[1] / "exports" / "customers.csv"


def scores(raw):
    return pd.DataFrame(
        {"customerid": raw["customerid"], "churn": (raw["churn"] == "Yes").astype(int), "p_churn": 0.25}
    )


def test_only_the_score_column_changes(full_raw):
    export = pd.read_csv(EXPORT)
    updated = refresh(export, full_raw, scores(full_raw))
    assert (updated["pred_prob"] == 0.25).all()
    pd.testing.assert_frame_equal(updated.drop(columns="pred_prob"), export.drop(columns="pred_prob"))


def test_mismatched_inputs_are_refused(full_raw):
    export = pd.read_csv(EXPORT)
    with pytest.raises(ValueError, match="this raw file"):
        refresh(export, full_raw, scores(full_raw).iloc[::-1])
    with pytest.raises(ValueError, match="do not match"):
        refresh(export.assign(tenure=export["tenure"] + 1), full_raw, scores(full_raw))


def test_committed_scores_are_not_in_sample():
    export = pd.read_csv(EXPORT)
    # In-sample scores for this model reach about 0.95; honest ones are near 0.84.
    assert 0.80 < roc_auc_score(export["churn"], export["pred_prob"]) < 0.88
