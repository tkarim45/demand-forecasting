# 📈 Demand Forecasting: baselines vs ML, backtested honestly

> A productionized demand-forecasting system: multiple model classes (naive baselines →
> Holt-Winters → LightGBM), a **rolling-origin (time-series) backtest** that scores every
> model on **MAPE / sMAPE / MAE / RMSE** across folds and SKUs, and a deployed **forecast
> API** with prediction intervals. Self-contained (synthetic multi-SKU data), runs offline.

Forecasting is a *distinct business problem* teams hire for, and the thing that separates a
real forecaster from a notebook is **honest evaluation**: never test on the past, always
fit-then-forecast forward, and always beat the naive baseline before claiming anything.

---


## Architecture

![architecture](docs/assets/architecture.png)

*Interactive/exportable version: [`docs/assets/architecture.html`](docs/assets/architecture.html).*

## Models

| Model | What it is |
|---|---|
| `naive` | repeat the last value, the bar everything must clear |
| `seasonal_naive` | repeat last week's pattern (weekly seasonality) |
| `moving_avg` | mean of the last 7 days |
| `holt_winters` | additive level + trend + seasonal, **implemented from scratch** |
| `lightgbm` | lag/rolling/calendar features, **recursive** multi-step forecast |

---

## Rolling-origin backtest

At each of N cutoffs near the end of every series, fit on the history *up to* the cutoff and
forecast the next `horizon` days, then compare to actuals. This is the only valid way to
estimate forward error (no leakage from the future).

```
$ dforecast-backtest
rolling-origin backtest · horizon=14 · folds=4 · 32 evaluations
--------------------------------------------------------
model              MAPE    sMAPE      MAE     RMSE
holt_winters      9.18%    8.84%    10.81    16.09  ◄ best
lightgbm          9.25%    8.89%    11.54    16.62
seasonal_naive   11.12%   10.34%    13.06    19.93
moving_avg       16.86%   15.65%    22.20    27.52
naive            19.85%   17.83%    24.94    30.49
```

The headline: **Holt-Winters and LightGBM roughly halve the naive baseline's error**
(MAPE 9.2% vs 19.9%), and the backtest *proves* it on held-out future windows, with the
gap measured, not assumed.

---

## Quickstart

> Uses the conda **`personal`** env (per environment conventions, never `base`).

```bash
PY=~/miniconda3/envs/personal/bin/python
$PY -m pip install -e ".[all]"

dforecast-data                       # synthetic multi-SKU demand (trend+seasonality+promo)
dforecast-backtest                   # rolling-origin leaderboard across all models

# forecast API
$PY -m uvicorn api.main:app --port 8000
#   GET /series   ·   POST /forecast {"series_id": "sku_00", "horizon": 14, "model": "lightgbm"}
#   -> dated point forecast + 95% prediction interval
```

---

## Architecture

```
data.py     synthetic multi-SKU demand (level+trend+weekly/yearly seasonality+promo+noise)
   │
models.py   naive · seasonal_naive · moving_avg · holt_winters · lightgbm  (one interface)
   │
backtest.py rolling-origin folds → metrics.py (MAPE/sMAPE/MAE/RMSE) → leaderboard
   │
api/main.py POST /forecast → point forecast + prediction interval per SKU
```

---

## Repo layout

```
demand-forecasting/
├── src/dforecast/
│   ├── data.py      synthetic multi-SKU demand generator
│   ├── models.py    forecasters (baselines · Holt-Winters · LightGBM), one interface
│   ├── metrics.py   MAE · RMSE · MAPE · sMAPE (zero-safe)
│   ├── backtest.py  rolling-origin backtest + leaderboard
│   └── config.py    horizon, season, folds, paths
├── api/main.py      FastAPI /series · /forecast (point + interval)
├── tests/           metrics · forecaster contracts · "ML beats naive" backtest — 6 cases
└── pyproject.toml · Dockerfile · Makefile · .github/workflows/ci.yml
```

---

## Résumé framing

> *Built a demand-forecasting system spanning naive baselines, from-scratch Holt-Winters,
> and a LightGBM recursive forecaster; evaluated with a rolling-origin backtest (MAPE/sMAPE/
> MAE/RMSE across folds and SKUs) where the ML model beat the naive baseline; deployed as a
> forecast API with prediction intervals.*

## License
MIT (`LICENSE`).
