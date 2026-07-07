"""Liquidity features: average turnover, turnover ratio, and Amihud illiquidity.

All trailing-window, point-in-time. These both describe tradeability and carry a real
cross-sectional signal (illiquidity premium / low-turnover effects).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config

LIQUIDITY_FEATURES = ["adv_21", "turnover_ratio_21", "amihud_21"]


def add_liquidity_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Append liquidity features. Expects a cleaned panel."""
    if cfg is None:
        cfg = load_config()
    w = int(cfg["features"]["liquidity_window"])

    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    value = out["value"].fillna(0.0).astype(float)

    # Average daily traded value (log for scale); trailing mean.
    adv = value.groupby(out["ticker"], sort=False).transform(
        lambda s: s.rolling(w, min_periods=w).mean()
    )
    out["adv_21"] = np.log1p(adv)

    # Turnover ratio: traded value relative to free-float market cap proxy.
    float_cap = (out["close"] * out["tradeable_shares"]).replace(0.0, np.nan)
    turn = (out["value"] / float_cap).astype(float)
    out["turnover_ratio_21"] = turn.groupby(out["ticker"], sort=False).transform(
        lambda s: s.rolling(w, min_periods=w).mean()
    )

    # Amihud illiquidity: |daily return| / traded value (scaled), trailing mean.
    amihud = (out["daily_return"].abs() / value.replace(0.0, np.nan)) * 1e9
    out["amihud_21"] = amihud.groupby(out["ticker"], sort=False).transform(
        lambda s: s.rolling(w, min_periods=w).mean()
    )
    return out
