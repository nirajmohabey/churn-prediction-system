import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from churn_ml.ingestion import load_raw_csv  # noqa: E402


@pytest.fixture(scope="session")
def full_raw():
    return load_raw_csv(ROOT / "data" / "raw" / "telco_churn.csv")


@pytest.fixture
def raw(full_raw):
    # Includes customers with blank total charges.
    blank = full_raw[full_raw["tenure"] == 0]
    rest = full_raw[full_raw["tenure"] > 0].sample(1200, random_state=0)
    return full_raw.loc[sorted([*blank.index, *rest.index])].reset_index(drop=True)
