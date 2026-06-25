"""Forecast error metrics. sMAPE/MAPE guard against divide-by-zero on low-demand days."""
from __future__ import annotations

import numpy as np


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def mape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    mask = y != 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def smape(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    denom = (np.abs(y) + np.abs(yhat))
    mask = denom != 0
    if not mask.any():
        return 0.0
    return float(np.mean(2 * np.abs(yhat[mask] - y[mask]) / denom[mask]) * 100)


def all_metrics(y, yhat) -> dict:
    return {"mae": round(mae(y, yhat), 3), "rmse": round(rmse(y, yhat), 3),
            "mape": round(mape(y, yhat), 3), "smape": round(smape(y, yhat), 3)}
