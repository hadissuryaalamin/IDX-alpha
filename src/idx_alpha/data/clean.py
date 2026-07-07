"""Cleaning layer: turn the raw IDX panel into a well-defined cleaned panel.

Handles the documented data quirks explicitly:
- Zero-volume no-trade days (~11%): mark them; treat 0 price fields as missing.
- ``open``/``first_trade`` == 0 (~79%) and the ``first_trade`` -99999999 sentinel:
  converted to NaN so they are never mistaken for real prices.
- Splits / corporate actions: ``prev_close`` is exchange-adjusted, so the same-row
  ``close/prev_close - 1`` is already the split-safe economic daily return. We detect
  corp-action days (where ``prev_close`` deviates from the prior close) for
  transparency and build a back-adjusted ``adj_close`` for plotting, but downstream
  returns rely on the robust ``daily_return`` column.

The cleaning is point-in-time safe for ``daily_return``: it uses only same-row
fields. ``adj_close`` deliberately folds in future splits and is reference-only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config
from idx_alpha.data.remarks import parse_remarks


def clean_panel(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Return a cleaned copy of the raw panel.

    Adds: ``no_trade``, ``daily_return``, ``split_factor``, ``is_corp_action``,
    ``adj_close``, and remarks-derived flags (``rmk_is_ex``, ``rmk_is_cum``).
    Converts configured zero-price fields and the first_trade sentinel to NaN.
    """
    if cfg is None:
        cfg = load_config()
    ccfg = cfg["cleaning"]
    out = df.sort_values(["ticker", "date"]).reset_index(drop=True).copy()

    # --- 1. No-trade days ------------------------------------------------
    out["no_trade"] = out["volume"] <= 0

    # --- 2. Zero / sentinel price fields -> NaN --------------------------
    sentinel_floor = float(ccfg["sentinel_floor"])
    for col in ccfg["zero_as_missing_price_fields"]:
        if col in out.columns:
            out[col] = out[col].where(out[col] > 0, np.nan)
    if "first_trade" in out.columns:
        out["first_trade"] = out["first_trade"].where(out["first_trade"] > sentinel_floor, np.nan)

    if (out["close"] <= 0).any():
        raise ValueError("Found non-positive close prices; raw contract should forbid this.")

    # --- 3. Split-safe daily return (same-row close/prev_close) ----------
    prev = out["prev_close"].where(out["prev_close"] > 0, np.nan)
    out["daily_return"] = out["close"] / prev - 1.0
    first_mask = ~out.duplicated(subset=["ticker"], keep="first")
    out.loc[first_mask, "daily_return"] = np.nan

    # --- 4. Corp-action detection (transparency) ------------------------
    prior_close = out.groupby("ticker", sort=False)["close"].shift(1)
    gap = prior_close / prev
    tol = float(ccfg["split_ratio_tol"])
    is_ca = gap.notna() & ((gap > 1.0 + tol) | (gap < 1.0 / (1.0 + tol)))
    out["is_corp_action"] = is_ca.fillna(False).to_numpy()
    out["split_factor"] = np.where(out["is_corp_action"].to_numpy(), gap.to_numpy(), 1.0)

    # --- 5. Back-adjusted close (reference-only; NOT point-in-time) ------
    # adj_multiplier[t] = product of split_factor[s] for s after t
    #                   = total_product / cumprod_incl[t].
    grp = out.groupby("ticker", sort=False)["split_factor"]
    cumprod_incl = grp.cumprod().to_numpy()
    total = grp.transform("prod").to_numpy()
    out["adj_close"] = out["close"].to_numpy() * (total / cumprod_incl)

    # --- 6. Remarks flags ------------------------------------------------
    flags = parse_remarks(out["remarks"])
    out["rmk_is_ex"] = flags["is_ex"].to_numpy()
    out["rmk_is_cum"] = flags["is_cum"].to_numpy()

    return out
