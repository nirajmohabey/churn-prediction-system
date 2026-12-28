#!/usr/bin/env python3
"""
Main entry point: ingest → split → preprocess → train/evaluate → SHAP.

Examples:
  python run_pipeline.py
  python run_pipeline.py --source sql   # requires DB_* env vars
  python run_pipeline.py --skip-shap
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (ROOT, ROOT / "src"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

from churn_ml.pipeline import main

if __name__ == "__main__":
    main()
