"""The signature anti-leakage tests.

Invariant (§6 of BUILD_PLAN): mutating any data on day T+1..end must NOT change any
FEATURE value computed for day T. Labels are exempt — a forward-return label is
*meant* to use future data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config
from idx_alpha.data.clean import clean_panel
from idx_alpha.features.build import RAW_FEATURES, build_features, feature_columns
from idx_alpha.labels import label_col


def _pipeline(raw: pd.DataFrame) -> pd.DataFrame:
    return build_features(clean_panel(raw))


def test_future_mutation_does_not_change_past_features(synthetic_panel):
    cfg = load_config()
    feats = _pipeline(synthetic_panel)
    dates = np.sort(feats["date"].unique())
    T = dates[80]  # enough trailing history; future days remain

    cols = RAW_FEATURES + feature_columns()
    snap = feats[feats["date"] == T].sort_values("ticker").set_index("ticker")[cols].copy()

    # Corrupt every row strictly after T.
    rng = np.random.default_rng(123)
    corrupt = synthetic_panel.copy()
    fut = corrupt["date"] > T
    n = int(fut.sum())
    assert n > 0
    corrupt.loc[fut, "close"] = rng.uniform(100, 5000, n)
    corrupt.loc[fut, "prev_close"] = rng.uniform(100, 5000, n)
    corrupt.loc[fut, "volume"] = rng.uniform(0, 1e7, n)
    corrupt.loc[fut, "high"] = rng.uniform(100, 5000, n)
    corrupt.loc[fut, "low"] = rng.uniform(100, 5000, n)

    feats2 = _pipeline(corrupt)
    snap2 = feats2[feats2["date"] == T].sort_values("ticker").set_index("ticker")[cols].copy()

    # Byte-for-byte identical (NaNs in same places, finite values exactly equal).
    pd.testing.assert_frame_equal(snap, snap2, check_exact=True)

    # Sanity: the label DID change for at least one earlier date (future is used).
    lc = label_col(cfg)
    lbl1 = feats[feats["date"] == T].sort_values("ticker")[lc].to_numpy()
    lbl2 = feats2[feats2["date"] == T].sort_values("ticker")[lc].to_numpy()
    assert not np.allclose(np.nan_to_num(lbl1), np.nan_to_num(lbl2))


def test_label_equals_independent_forward_return(synthetic_panel):
    """Label for (T, ticker) must equal the realized T->T+k close-to-close return
    computed independently (split-safe compounding)."""
    cfg = load_config()
    k = int(cfg["labels"]["horizon_k"])
    cleaned = clean_panel(synthetic_panel)
    feats = build_features(cleaned)
    lc = label_col(cfg)

    # Independent recomputation from daily_return compounding.
    for ticker, g in cleaned.groupby("ticker"):
        g = g.sort_values("date").reset_index(drop=True)
        r = g["daily_return"].to_numpy()
        for i in range(len(g) - k):
            indep = np.prod(1.0 + r[i + 1 : i + 1 + k]) - 1.0
            date_i = g.loc[i, "date"]
            got = feats[(feats["ticker"] == ticker) & (feats["date"] == date_i)][lc]
            if got.notna().all() and not np.isnan(indep):
                assert abs(float(got.iloc[0]) - indep) < 1e-9
        break  # one ticker is enough for the alignment guarantee
