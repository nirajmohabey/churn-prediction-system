#!/usr/bin/env python3
"""Compare a new customer CSV with the training baseline and score distribution.

  python check_drift.py path/to/new_customers.csv

Exits 0 when stable or only worth a look, 2 when any feature or the score shifted clearly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import joblib  # noqa: E402

import config  # noqa: E402
from churn_ml.ingestion import load_raw_csv  # noqa: E402
from churn_ml.monitoring import check_drift  # noqa: E402
from churn_ml.predict import predict_raw  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args(argv)

    baseline = json.loads(Path(config.DRIFT_BASELINE_PATH).read_text(encoding="utf-8"))
    raw = load_raw_csv(args.csv)
    try:
        scores, note = predict_raw(
            joblib.load(config.PREPROCESSOR_PATH), joblib.load(config.MODEL_XGB_PATH), raw
        ), None
    except ValueError as exc:
        # An unseen category cannot be scored, but it is exactly what this check should surface.
        scores, note = None, f"Scores not checked: {exc}"
    result = check_drift(baseline, raw, scores)
    if note:
        result["note"] = note
        result["status"] = "alert"
    print(json.dumps(result, indent=2))
    return 2 if result["status"] == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
