"""Tests for the cleaning layer."""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.data.clean import clean_panel


def test_no_trade_flagged(synthetic_panel):
    out = clean_panel(synthetic_panel)
    assert out["no_trade"].dtype == bool
    # Every zero-volume row is a no-trade row and vice versa.
    assert (
        out["no_trade"]
        == (synthetic_panel.sort_values(["ticker", "date"]).reset_index(drop=True)["volume"] <= 0)
    ).all()


def test_zero_price_fields_become_nan(synthetic_panel):
    out = clean_panel(synthetic_panel)
    nt = out["no_trade"]
    # On no-trade days, open/high/low were 0 in the raw panel -> NaN now.
    for col in ["open", "high", "low", "first_trade"]:
        assert out.loc[nt, col].isna().all()
    # close is always valid.
    assert out["close"].notna().all() and (out["close"] > 0).all()


def test_first_trade_sentinel_removed():
    df = _minimal_two_row_panel()
    df.loc[0, "first_trade"] = -99999999.0
    out = clean_panel(df)
    assert out["first_trade"].isna().iloc[0]


def test_daily_return_matches_definition(synthetic_panel):
    out = clean_panel(synthetic_panel)
    expected = out["close"] / out["prev_close"] - 1.0
    # First row per ticker is NaN by construction.
    first = ~out.duplicated(subset=["ticker"], keep="first")
    mask = ~first & out["prev_close"].notna()
    assert np.allclose(out.loc[mask, "daily_return"], expected.loc[mask], atol=1e-12)
    assert out.loc[first, "daily_return"].isna().all()


def test_split_is_return_continuous():
    """A 2:1 split (prev_close halved by the exchange) must NOT create a fake -50%
    daily return, and must be flagged as a corp action."""
    df = _minimal_two_row_panel(n=4, ticker="SPLT")
    # Day 2: price 'halves' in nominal terms but exchange sets prev_close to the
    # adjusted prior close, so close/prev_close stays ~flat.
    df.loc[2, "prev_close"] = df.loc[1, "close"] / 2.0
    df.loc[2, "close"] = df.loc[2, "prev_close"] * 1.00  # ~flat economic move
    df.loc[2, "change"] = df.loc[2, "close"] - df.loc[2, "prev_close"]
    out = clean_panel(df)
    r2 = out.loc[out["date"] == df.loc[2, "date"], "daily_return"].iloc[0]
    assert abs(r2) < 0.05  # no fake crash
    assert bool(out.loc[out["date"] == df.loc[2, "date"], "is_corp_action"].iloc[0])


def test_cleaning_is_point_in_time_for_returns():
    """Mutating a future row must not change daily_return of an earlier row."""
    df = _minimal_two_row_panel(n=6, ticker="PIT")
    base = clean_panel(df)
    r_at_2 = base.loc[base["date"] == df.loc[2, "date"], "daily_return"].iloc[0]
    df2 = df.copy()
    df2.loc[4:, ["close", "prev_close", "volume"]] = 12345.0  # corrupt the future
    df2.loc[4:, "prev_close"] = 12000.0
    after = clean_panel(df2)
    r_at_2_after = after.loc[after["date"] == df.loc[2, "date"], "daily_return"].iloc[0]
    assert r_at_2 == r_at_2_after


def _minimal_two_row_panel(n: int = 2, ticker: str = "AAAA") -> pd.DataFrame:
    dates = pd.bdate_range("2022-01-03", periods=n)
    price = 1000.0
    rows = []
    prev = price
    for d in dates:
        price = price * 1.01
        rows.append(
            {
                "date": d,
                "ticker": ticker,
                "name": "T",
                "prev_close": prev,
                "open": price,
                "first_trade": price,
                "high": price,
                "low": price,
                "close": price,
                "change": price - prev,
                "volume": 1e6,
                "value": 1e9,
                "frequency": 100.0,
                "foreign_buy": 0.0,
                "foreign_sell": 0.0,
                "listed_shares": 1e9,
                "tradeable_shares": 5e8,
                "weight_for_index": 0.01,
                "bid": price,
                "bid_volume": 1e4,
                "offer": price,
                "offer_volume": 1e4,
                "remarks": "--U-2130000000H111------------",
            }
        )
        prev = price
    return pd.DataFrame(rows)
