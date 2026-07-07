"""Price-based features: momentum, short-term reversal, volatility.

All features are point-in-time: the value for (T, ticker) uses only ``daily_return``
observations up to and including day T for that ticker. ``daily_return`` is the
split-safe same-row return produced by the cleaning layer, so momentum compounds
correctly across corporate actions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config

# Feature columns this module produces (raw, pre-standardization).
MOMENTUM_FEATURES = ["ret_21", "ret_63", "reversal_5", "vol_21"]


def add_momentum_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Append momentum/reversal/volatility features. Expects a cleaned panel."""
    if cfg is None:
        cfg = load_config()
    fcfg = cfg["features"]
    w_mom = fcfg["momentum_windows"]  # e.g. [21, 63]
    w_vol = int(fcfg["volatility_window"])
    w_rev = int(fcfg["reversal_window"])

    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    lr = np.log1p(out["daily_return"])
    g = lr.groupby(out["ticker"], sort=False)

    def cum_ret(window: int) -> pd.Series:
        s = g.transform(lambda x: x.rolling(window, min_periods=window).sum())
        return np.expm1(s)

    out["ret_21"] = cum_ret(int(w_mom[0]))
    out["ret_63"] = cum_ret(int(w_mom[1]))
    out["reversal_5"] = cum_ret(w_rev)
    out["vol_21"] = out.groupby("ticker", sort=False)["daily_return"].transform(
        lambda x: x.rolling(w_vol, min_periods=w_vol).std()
    )
    return out
