"""Tradeable universe: the liquidity filter that gates the backtest (§5).

A name is tradeable on day T only if, over a trailing window ending at T, it clears
all of: median IDR turnover, fraction of non-zero-volume days, and a price floor.
This is point-in-time (trailing window only) and mandatory before any position is
formed — most of the 976 tickers are effectively untradeable small-caps.
"""

from __future__ import annotations

import pandas as pd

from idx_alpha.config import load_config


def add_tradeable_flag(cleaned: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Append a boolean ``tradeable`` column to a cleaned panel.

    Uses trailing-window statistics ending at (and including) each day T.
    """
    if cfg is None:
        cfg = load_config()
    u = cfg["universe"]
    w = int(u["liquidity_window"])
    min_val = float(u["min_median_value_idr"])
    min_frac = float(u["min_nonzero_volume_frac"])
    min_price = float(u["min_price_idr"])

    out = cleaned.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    g = out.groupby("ticker", sort=False)

    med_val = g["value"].transform(lambda s: s.rolling(w, min_periods=w).median())
    traded = (out["volume"].fillna(0.0) > 0).astype(float)
    nz_frac = traded.groupby(out["ticker"], sort=False).transform(
        lambda s: s.rolling(w, min_periods=w).mean()
    )

    out["tradeable"] = (
        med_val.ge(min_val).fillna(False)
        & nz_frac.ge(min_frac).fillna(False)
        & out["close"].ge(min_price).fillna(False)
    )
    return out


def tradeable_mask(cleaned: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Return just the keys and the tradeable flag: (date, ticker, tradeable)."""
    flagged = add_tradeable_flag(cleaned, cfg)
    return flagged[["date", "ticker", "tradeable"]]
