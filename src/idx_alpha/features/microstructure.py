"""Microstructure features from the closing bid/offer: spread and order imbalance.

Bid/offer are 0 when no quote is present; the cleaning layer already converts those to
NaN, so spreads are only computed where a two-sided quote exists. Trailing means smooth
day-to-day quote noise. Point-in-time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config

MICROSTRUCTURE_FEATURES = ["spread_21", "quote_imbalance_21"]


def add_microstructure_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Append bid/offer spread and quote-imbalance features. Expects a cleaned panel."""
    if cfg is None:
        cfg = load_config()
    w = int(cfg["features"]["liquidity_window"])

    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()

    mid = (out["bid"] + out["offer"]) / 2.0
    spread = (out["offer"] - out["bid"]) / mid.replace(0.0, np.nan)
    # Guard against crossed/garbage quotes.
    spread = spread.where((spread >= 0) & (spread < 1.0), np.nan)
    out["spread_21"] = spread.groupby(out["ticker"], sort=False).transform(
        lambda s: s.rolling(w, min_periods=max(5, w // 4)).mean()
    )

    denom = (out["bid_volume"].fillna(0.0) + out["offer_volume"].fillna(0.0)).replace(0.0, np.nan)
    imb = (out["bid_volume"].fillna(0.0) - out["offer_volume"].fillna(0.0)) / denom
    out["quote_imbalance_21"] = imb.groupby(out["ticker"], sort=False).transform(
        lambda s: s.rolling(w, min_periods=max(5, w // 4)).mean()
    )
    return out
