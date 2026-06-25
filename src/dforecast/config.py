"""Paths + forecasting defaults."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.getenv("DF_ROOT", Path(__file__).resolve().parents[2]))
DATA_PARQUET = ROOT / "data" / "demand.parquet"
RESULTS = ROOT / "reports"

SEASON = 7          # weekly seasonality on daily data
HORIZON = 14        # forecast horizon (days)
N_FOLDS = 4         # rolling-origin backtest folds
