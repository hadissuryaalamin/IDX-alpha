"""End-to-end integration on the real panel (skipped in CI via `needs_data`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from idx_alpha.config import load_config
from idx_alpha.data.clean import clean_panel
from idx_alpha.data.contracts import validate_cleaned, validate_raw
from idx_alpha.data.load import load_panel
from idx_alpha.features.build import ALL_FEATURES, build_features
from idx_alpha.labels import label_col

RAW = Path("data/raw/panel.parquet")
pytestmark = pytest.mark.needs_data


@pytest.fixture(scope="module")
def real_cleaned():
    if not RAW.exists():
        pytest.skip("raw panel not available (run dvc pull)")
    return clean_panel(load_panel())


def test_real_contracts_pass():
    if not RAW.exists():
        pytest.skip("raw panel not available")
    raw = load_panel()
    validate_raw(raw)
    validate_cleaned(clean_panel(raw))


def test_real_features_leakage_on_slice(real_cleaned):
    cfg = load_config()
    # Take a manageable slice of liquid tickers to keep the test fast.
    tickers = real_cleaned["ticker"].value_counts().head(20).index
    sub = real_cleaned[real_cleaned["ticker"].isin(tickers)].copy()
    feats = build_features(sub, cfg, raw_features=ALL_FEATURES)

    dates = np.sort(feats["date"].unique())
    T = dates[len(dates) // 2]
    zcols = [f"{c}_z" for c in ALL_FEATURES] + ALL_FEATURES
    snap = feats[feats["date"] == T].sort_values("ticker").set_index("ticker")[zcols]

    rng = np.random.default_rng(0)
    corrupt = sub.copy()
    fut = corrupt["date"] > T
    n = int(fut.sum())
    for col in ["close", "prev_close", "volume", "high", "low"]:
        corrupt.loc[fut, col] = rng.uniform(50, 5000, n)
    feats2 = build_features(corrupt, cfg, raw_features=ALL_FEATURES)
    snap2 = feats2[feats2["date"] == T].sort_values("ticker").set_index("ticker")[zcols]
    import pandas as pd

    pd.testing.assert_frame_equal(snap, snap2, check_exact=True)


def test_real_label_horizon(real_cleaned):
    cfg = load_config()
    feats = build_features(real_cleaned, cfg, raw_features=ALL_FEATURES)
    lc = label_col(cfg)
    # Label exists for most rows and is bounded (IDX daily limits compound modestly).
    assert feats[lc].notna().mean() > 0.9
    assert feats[lc].max() < 20.0
