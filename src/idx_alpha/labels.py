"""Forward-return labels (leakage-safe).

Label for (T, ticker) = the realized close-to-close return from T to T+k, computed by
compounding the split-safe ``daily_return`` over days T+1 .. T+k. It uses only future
information relative to T (which is correct for a *label*), and is NaN for the last k
rows of each ticker where the full horizon is not observed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config


def add_forward_return(
    df: pd.DataFrame, k: int | None = None, cfg: dict | None = None
) -> pd.DataFrame:
    """Append a ``fwd_ret_k`` column: the T->T+k forward return.

    Implemented as sum of log-returns over the next k days, per ticker, then expm1.
    NaN-propagating: if any of the k future days is missing, the label is NaN (safe).
    """
    if cfg is None:
        cfg = load_config()
    if k is None:
        k = int(cfg["labels"]["horizon_k"])

    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()
    lr = np.log1p(out["daily_return"])
    g = lr.groupby(out["ticker"], sort=False)
    # Sum of log-returns for days T+1 .. T+k.
    fwd_log = sum(g.shift(-i) for i in range(1, k + 1))
    out[f"fwd_ret_{k}"] = np.expm1(fwd_log)
    return out


def label_col(cfg: dict | None = None) -> str:
    if cfg is None:
        cfg = load_config()
    return f"fwd_ret_{int(cfg['labels']['horizon_k'])}"
