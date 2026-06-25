"""Metrics, forecaster contracts, and the key claim: ML/ETS beats the naive baseline."""
import numpy as np
import pandas as pd

from dforecast.backtest import rolling_backtest
from dforecast.data import generate
from dforecast.metrics import mae, mape, rmse, smape
from dforecast.models import (
    HoltWintersForecaster, NaiveForecaster, SeasonalNaiveForecaster, all_models,
)


def _series(n=120):
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    t = np.arange(n)
    vals = 100 + 0.2 * t + 15 * np.sin(2 * np.pi * (t % 7) / 7)
    return pd.Series(vals, index=idx)


def test_metrics_known_values():
    y, yhat = [10, 20, 30], [12, 18, 33]
    assert mae(y, yhat) == (2 + 2 + 3) / 3
    assert rmse(y, yhat) > 0
    assert 0 < mape(y, yhat) < 100 and smape(y, yhat) >= 0


def test_naive_repeats_last():
    s = _series()
    fc = NaiveForecaster().forecast(s, 5)
    assert len(fc) == 5 and np.allclose(fc, s.iloc[-1])


def test_seasonal_naive_repeats_pattern():
    s = _series()
    fc = SeasonalNaiveForecaster(season=7).forecast(s, 14)
    assert len(fc) == 14
    assert np.allclose(fc[:7], fc[7:14])  # two identical weekly cycles


def test_holt_winters_length_and_nonneg():
    fc = HoltWintersForecaster().forecast(_series(), 14)
    assert len(fc) == 14 and (fc >= 0).all()


def test_all_models_return_horizon():
    s = _series()
    for m in all_models():
        assert len(m.forecast(s, 10)) == 10


def test_a_real_model_beats_naive_on_backtest():
    df = generate(n_series=4, days=400, seed=3)
    res = rolling_backtest(df, all_models(), horizon=14, n_folds=3)
    lb = res["leaderboard"]
    naive_mape = lb["naive"]["mape"]
    best_mape = min(m["mape"] for m in lb.values())
    # at least one ETS/ML model must beat the naive baseline
    assert best_mape < naive_mape
