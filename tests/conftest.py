"""Shared pytest fixtures and markers.

Markers
-------
needs_data : test requires the DVC-tracked raw panel (skipped in CI).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_data: requires the DVC-tracked raw panel (skipped in CI)"
    )


@pytest.fixture
def synthetic_panel() -> pd.DataFrame:
    """A small deterministic panel mimicking the real schema and its quirks.

    Two liquid tickers over ~120 trading days, plus injected no-trade (zero-volume)
    days and one split, so cleaning/feature logic can be tested without real data.
    """
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2022-01-03", periods=120)
    rows = []
    for ticker in ["AAAA", "BBBB"]:
        price = 1000.0
        prev = price
        for i, d in enumerate(dates):
            ret = rng.normal(0, 0.02)
            price = max(50.0, price * (1 + ret))
            no_trade = (i % 17 == 0) and i > 0  # periodic no-trade day
            vol = 0.0 if no_trade else float(rng.integers(1e5, 1e7))
            val = 0.0 if no_trade else vol * price
            rows.append(
                {
                    "date": d,
                    "ticker": ticker,
                    "name": f"{ticker} Corp",
                    "prev_close": prev,
                    "open": 0.0 if no_trade else price * (1 + rng.normal(0, 0.005)),
                    "first_trade": 0.0 if no_trade else price,
                    "high": 0.0 if no_trade else price * 1.01,
                    "low": 0.0 if no_trade else price * 0.99,
                    "close": price,
                    "change": price - prev,
                    "volume": vol,
                    "value": val,
                    "frequency": 0.0 if no_trade else float(rng.integers(10, 500)),
                    "foreign_buy": vol * 0.1,
                    "foreign_sell": vol * 0.08,
                    "listed_shares": 1e9,
                    "tradeable_shares": 5e8,
                    "weight_for_index": 0.01,
                    "bid": 0.0 if no_trade else price * 0.999,
                    "bid_volume": 0.0 if no_trade else 1e4,
                    "offer": 0.0 if no_trade else price * 1.001,
                    "offer_volume": 0.0 if no_trade else 1e4,
                    "remarks": "--U-2130000000H111------------",
                }
            )
            prev = price
    df = pd.DataFrame(rows)
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


@pytest.fixture
def wide_panel() -> pd.DataFrame:
    """A larger deterministic panel (40 tickers x ~400 days) for model/backtest tests.

    Injects a mild low-volatility signal so the model has something real to find:
    lower-vol names get a small positive drift.
    """
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2021-01-04", periods=400)
    rows = []
    for j in range(40):
        ticker = f"T{j:02d}"
        vol_level = 0.01 + 0.03 * (j / 40)  # cross-sectional spread in volatility
        drift = 0.0006 * (1.0 - j / 40)  # low-vol names drift up slightly
        price = 1000.0
        prev = price
        for d in dates:
            ret = rng.normal(drift, vol_level)
            price = max(50.0, price * (1 + ret))
            vol = float(rng.integers(1e5, 1e7))
            rows.append(
                {
                    "date": d,
                    "ticker": ticker,
                    "name": ticker,
                    "prev_close": prev,
                    "open": price,
                    "first_trade": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "change": price - prev,
                    "volume": vol,
                    "value": vol * price,
                    "frequency": 100.0,
                    "foreign_buy": float(rng.integers(0, 1e6)),
                    "foreign_sell": float(rng.integers(0, 1e6)),
                    "listed_shares": 1e9,
                    "tradeable_shares": 5e8,
                    "weight_for_index": 0.01,
                    "bid": price * 0.999,
                    "bid_volume": 1e4,
                    "offer": price * 1.001,
                    "offer_volume": 1e4,
                    "remarks": "--U-2130000000H111------------",
                }
            )
            prev = price
    return pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True)
