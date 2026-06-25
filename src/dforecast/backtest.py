"""Rolling-origin (time-series) backtest: at each cutoff, fit on the past and forecast the
held-out horizon — the honest way to evaluate a forecaster. Aggregates errors per model
across folds and series into a leaderboard.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import pandas as pd

from .config import DATA_PARQUET, HORIZON, N_FOLDS, RESULTS
from .metrics import all_metrics
from .models import all_models


def rolling_backtest(df: pd.DataFrame, models, horizon=HORIZON, n_folds=N_FOLDS) -> dict:
    per_model: dict[str, list[dict]] = defaultdict(list)
    n_evals = 0
    for sid, g in df.groupby("series_id"):
        s = g.sort_values("date").set_index("date")["demand"]
        n = len(s)
        for f in range(n_folds):
            cut = n - horizon * (n_folds - f)
            if cut < 60:                      # need enough history to fit
                continue
            hist = s.iloc[:cut]
            actual = s.iloc[cut:cut + horizon].values
            if len(actual) < horizon:
                continue
            for m in models:
                per_model[m.name].append(all_metrics(actual, m.forecast(hist, horizon)))
            n_evals += 1

    leaderboard = {}
    for name, rows in per_model.items():
        keys = rows[0].keys()
        leaderboard[name] = {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in keys}
    # rank by MAPE
    ranked = dict(sorted(leaderboard.items(), key=lambda kv: kv[1]["mape"]))
    return {"horizon": horizon, "n_folds": n_folds, "n_evaluations": n_evals,
            "leaderboard": ranked}


def main() -> None:
    ap = argparse.ArgumentParser(description="rolling-origin backtest across models")
    ap.add_argument("--data", default=str(DATA_PARQUET))
    ap.add_argument("--horizon", type=int, default=HORIZON)
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    res = rolling_backtest(df, all_models(), args.horizon, args.folds)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "backtest.json").write_text(json.dumps(res, indent=2))

    print(f"\nrolling-origin backtest · horizon={res['horizon']} · folds={res['n_folds']} · "
          f"{res['n_evaluations']} evaluations")
    print("-" * 56)
    print(f"{'model':16} {'MAPE':>8} {'sMAPE':>8} {'MAE':>8} {'RMSE':>8}")
    best = next(iter(res["leaderboard"]))
    for name, m in res["leaderboard"].items():
        star = " ◄ best" if name == best else ""
        print(f"{name:16} {m['mape']:>7.2f}% {m['smape']:>7.2f}% {m['mae']:>8.2f} {m['rmse']:>8.2f}{star}")


if __name__ == "__main__":
    main()
