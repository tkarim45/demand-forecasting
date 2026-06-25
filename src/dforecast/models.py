"""Forecasters with one interface: `forecast(history, horizon) -> np.ndarray`.

`history` is a date-indexed pandas Series of past demand. Models range from naive baselines
(the bar any ML model must clear) to additive Holt-Winters and a LightGBM lag-feature model
that forecasts recursively.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SEASON


class NaiveForecaster:
    name = "naive"

    def forecast(self, history: pd.Series, horizon: int) -> np.ndarray:
        return np.repeat(history.iloc[-1], horizon)


class SeasonalNaiveForecaster:
    name = "seasonal_naive"

    def __init__(self, season: int = SEASON):
        self.season = season

    def forecast(self, history: pd.Series, horizon: int) -> np.ndarray:
        last = history.iloc[-self.season:].values
        return np.array([last[i % self.season] for i in range(horizon)])


class MovingAverageForecaster:
    name = "moving_avg"

    def __init__(self, window: int = 7):
        self.window = window

    def forecast(self, history: pd.Series, horizon: int) -> np.ndarray:
        return np.repeat(history.iloc[-self.window:].mean(), horizon)


class HoltWintersForecaster:
    """Additive Holt-Winters (level + trend + seasonal), implemented from scratch."""

    name = "holt_winters"

    def __init__(self, season: int = SEASON, alpha=0.3, beta=0.05, gamma=0.3):
        self.season, self.alpha, self.beta, self.gamma = season, alpha, beta, gamma

    def forecast(self, history: pd.Series, horizon: int) -> np.ndarray:
        y = history.values.astype(float)
        m = self.season
        if len(y) < 2 * m:
            return np.repeat(y[-1], horizon)
        level = y[:m].mean()
        trend = (y[m:2 * m].mean() - y[:m].mean()) / m
        seas = [y[i] - level for i in range(m)]
        for t in range(len(y)):
            idx = t % m
            last_level = level
            level = self.alpha * (y[t] - seas[idx]) + (1 - self.alpha) * (level + trend)
            trend = self.beta * (level - last_level) + (1 - self.beta) * trend
            seas[idx] = self.gamma * (y[t] - level) + (1 - self.gamma) * seas[idx]
        n = len(y)
        out = [level + h * trend + seas[(n + h - 1) % m] for h in range(1, horizon + 1)]
        return np.clip(np.array(out), 0, None)


def _features(values: np.ndarray, dates: pd.DatetimeIndex, idx: int) -> dict:
    """Feature row for position `idx` from past values only."""
    def lag(k):
        return values[idx - k] if idx - k >= 0 else np.nan

    def roll(k):
        return values[max(0, idx - k):idx].mean() if idx > 0 else np.nan

    d = dates[idx]
    return {"lag_1": lag(1), "lag_7": lag(7), "lag_14": lag(14), "lag_28": lag(28),
            "roll_7": roll(7), "roll_28": roll(28),
            "dow": d.dayofweek, "doy": d.dayofyear, "month": d.month}


class LGBMForecaster:
    """LightGBM on lag/rolling/calendar features; forecasts recursively."""

    name = "lightgbm"

    def __init__(self, **kw):
        from lightgbm import LGBMRegressor

        self.model = LGBMRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, num_leaves=31,
                                   verbosity=-1, **kw)
        self.cols = ["lag_1", "lag_7", "lag_14", "lag_28", "roll_7", "roll_28",
                     "dow", "doy", "month"]

    def forecast(self, history: pd.Series, horizon: int) -> np.ndarray:
        values = history.values.astype(float)
        dates = pd.DatetimeIndex(history.index)
        rows = [_features(values, dates, i) for i in range(len(values))]
        X = pd.DataFrame(rows, columns=self.cols)
        train = X.dropna()
        if len(train) < 50:  # not enough history -> fall back to seasonal naive
            return SeasonalNaiveForecaster().forecast(history, horizon)
        self.model.fit(train[self.cols], values[train.index])

        # recursive multi-step forecast
        vals = list(values)
        future_dates = pd.date_range(dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
        all_dates = dates.append(future_dates)
        preds = []
        for h in range(horizon):
            i = len(vals)
            feat = _features(np.array(vals), all_dates, i)
            yhat = float(self.model.predict(pd.DataFrame([feat], columns=self.cols))[0])
            yhat = max(0.0, yhat)
            preds.append(yhat)
            vals.append(yhat)
        return np.array(preds)


def all_models() -> list:
    return [NaiveForecaster(), SeasonalNaiveForecaster(), MovingAverageForecaster(),
            HoltWintersForecaster(), LGBMForecaster()]
