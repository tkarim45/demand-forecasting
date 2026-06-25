"""Synthetic multi-SKU daily demand: level + trend + weekly/yearly seasonality + promo
spikes + noise. Deterministic, so the backtest is reproducible and offline.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import DATA_PARQUET


def generate(n_series: int = 8, days: int = 730, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2024-01-01")
    dates = pd.date_range(start, periods=days, freq="D")
    t = np.arange(days)

    frames = []
    for sid in range(n_series):
        base = rng.uniform(50, 300)
        trend = rng.uniform(-0.05, 0.15) * base / 100
        weekly_amp = rng.uniform(0.1, 0.4) * base
        yearly_amp = rng.uniform(0.05, 0.2) * base
        noise_sd = rng.uniform(0.05, 0.12) * base

        weekly = weekly_amp * np.sin(2 * np.pi * (t % 7) / 7 + rng.uniform(0, 6))
        yearly = yearly_amp * np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 6))
        level = base + trend * t

        # random promo days: a multiplicative spike
        promo = np.zeros(days)
        promo_days = rng.choice(days, size=days // 40, replace=False)
        promo[promo_days] = rng.uniform(0.3, 0.9, size=len(promo_days))

        demand = (level + weekly + yearly) * (1 + promo) + rng.normal(0, noise_sd, days)
        demand = np.clip(np.round(demand), 0, None)

        frames.append(pd.DataFrame({
            "series_id": f"sku_{sid:02d}", "date": dates, "demand": demand,
            "promo": (promo > 0).astype(int),
        }))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="generate synthetic demand data")
    ap.add_argument("--n-series", type=int, default=8)
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    df = generate(args.n_series, args.days, args.seed)
    DATA_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(DATA_PARQUET, index=False)
    print(f"wrote {len(df):,} rows · {df.series_id.nunique()} series · "
          f"{df.date.min().date()}..{df.date.max().date()} -> {DATA_PARQUET}")


if __name__ == "__main__":
    main()
