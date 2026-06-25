"""FastAPI forecast service.

  GET  /series                list available SKUs
  POST /forecast {series_id, horizon, model}  -> dated point forecast + prediction interval
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dforecast.config import DATA_PARQUET, HORIZON
from dforecast.data import generate
from dforecast.models import all_models

app = FastAPI(title="Demand Forecasting", version="0.1.0")

if DATA_PARQUET.exists():
    _df = pd.read_parquet(DATA_PARQUET)
else:                                  # self-seed so the API works out of the box
    _df = generate()
_models = {m.name: m for m in all_models()}


class ForecastRequest(BaseModel):
    series_id: str
    horizon: int = Field(HORIZON, ge=1, le=90)
    model: str = "lightgbm"


@app.get("/health")
def health():
    return {"status": "ok", "n_series": int(_df.series_id.nunique())}


@app.get("/series")
def series():
    return {"series": sorted(_df.series_id.unique())}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    if req.model not in _models:
        raise HTTPException(400, f"unknown model {req.model!r}; choose from {sorted(_models)}")
    g = _df[_df.series_id == req.series_id]
    if g.empty:
        raise HTTPException(404, f"unknown series {req.series_id!r}")
    s = g.sort_values("date").set_index("date")["demand"]

    yhat = _models[req.model].forecast(s, req.horizon)
    # prediction interval from recent demand volatility (simple, transparent)
    sd = float(s.iloc[-28:].std())
    future = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=req.horizon, freq="D")
    return {
        "series_id": req.series_id, "model": req.model, "horizon": req.horizon,
        "forecast": [
            {"date": d.date().isoformat(), "yhat": round(float(v), 2),
             "lower": round(max(0.0, v - 1.96 * sd), 2), "upper": round(float(v + 1.96 * sd), 2)}
            for d, v in zip(future, yhat)
        ],
    }
