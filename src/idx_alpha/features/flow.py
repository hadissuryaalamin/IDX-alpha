"""Foreign-flow features.

Net foreign flow (buy volume minus sell volume) normalized by traded volume over a
trailing window. Point-in-time: uses only data up to and including day T.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config

FLOW_FEATURES = ["foreign_flow_5"]


def add_flow_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Append foreign-flow features. Expects a cleaned panel."""
    if cfg is None:
        cfg = load_config()
    w = int(cfg["features"]["flow_window"])

    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    net = (out["foreign_buy"].fillna(0.0) - out["foreign_sell"].fillna(0.0)).astype(float)
    vol = out["volume"].fillna(0.0).astype(float)

    gnet = net.groupby(out["ticker"], sort=False)
    gvol = vol.groupby(out["ticker"], sort=False)
    net_sum = gnet.transform(lambda x: x.rolling(w, min_periods=w).sum())
    vol_sum = gvol.transform(lambda x: x.rolling(w, min_periods=w).sum())

    # Ratio in roughly [-1, 1]; undefined (0 volume window) -> NaN.
    out["foreign_flow_5"] = np.where(vol_sum > 0, net_sum / vol_sum, np.nan)
    return out
