"""Tests for feature construction, standardization, and purged CV."""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.cv import PurgedTimeSeriesSplit
from idx_alpha.data.clean import clean_panel
from idx_alpha.features.build import (
    RAW_FEATURES,
    build_features,
    cross_sectional_standardize,
    feature_columns,
)


def test_features_present_and_pit(synthetic_panel):
    feats = build_features(clean_panel(synthetic_panel))
    for c in RAW_FEATURES + feature_columns():
        assert c in feats.columns
    # Early rows lack a full window -> NaN momentum (no forward fill of history).
    first_dates = np.sort(feats["date"].unique())[:5]
    assert feats[feats["date"].isin(first_dates)]["ret_63"].isna().any()


def test_cross_sectional_zscore_is_within_date(synthetic_panel):
    feats = build_features(clean_panel(synthetic_panel))
    # For each date with >1 name and finite values, z-scores have ~0 mean.
    for _, g in feats.groupby("date"):
        z = g["ret_21_z"].dropna()
        if len(z) > 1:
            assert abs(z.mean()) < 1e-6 or len(z) == 1


def test_zscore_uses_only_that_dates_data():
    # Two dates, same within-date shape -> identical z-scores. Confirms no mixing.
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-01-03", "2022-01-03", "2022-01-04", "2022-01-04"]),
            "x": [1.0, 3.0, 100.0, 300.0],
        }
    )
    out = cross_sectional_standardize(df, ["x"], winsorize_z=5.0)
    d1 = out[out["date"] == "2022-01-03"]["x_z"].to_numpy()
    d2 = out[out["date"] == "2022-01-04"]["x_z"].to_numpy()
    assert np.allclose(d1, d2)


def test_purged_cv_has_embargo_gap(synthetic_panel):
    feats = build_features(clean_panel(synthetic_panel))
    dates = feats["date"]
    splitter = PurgedTimeSeriesSplit(n_splits=3, embargo_days=5, min_train_days=40)
    all_dates = np.sort(feats["date"].to_numpy())
    n_folds = 0
    for train_pos, val_pos in splitter.split(dates):
        n_folds += 1
        train_dates = pd.to_datetime(dates.iloc[train_pos].unique())
        val_dates = pd.to_datetime(dates.iloc[val_pos].unique())
        # Forward-chaining: all training dates precede all validation dates.
        assert train_dates.max() < val_dates.min()
        # Embargo gap: at least `embargo_days` trading days purged between the
        # last training date and the first validation date.
        tmax = np.datetime64(train_dates.max())
        vmin = np.datetime64(val_dates.min())
        purged = int(((all_dates > tmax) & (all_dates < vmin)).sum())
        assert purged >= 5
    assert n_folds >= 1
