"""Tests for LightGBM training under purged CV."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from idx_alpha.config import load_config
from idx_alpha.data.clean import clean_panel
from idx_alpha.features.build import build_features, feature_columns
from idx_alpha.model.train import train


def _small_cfg():
    cfg = copy.deepcopy(load_config())
    cfg["cv"]["n_splits"] = 3
    cfg["cv"]["min_train_days"] = 150
    cfg["cv"]["embargo_days"] = 5
    cfg["model"]["n_estimators"] = 60
    cfg["model"]["min_names_per_day"] = 10
    return cfg


def _strong_signal_panel() -> pd.DataFrame:
    """Panel with a strong, persistent cross-sectional drift and low noise, so
    momentum genuinely predicts forward returns (a positive-control for the model)."""
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2021-01-04", periods=400)
    rows = []
    for j in range(40):
        mu = -0.002 + 0.004 * (j / 39)  # persistent daily drift, -0.2%..+0.2%
        price = 1000.0
        prev = price
        for d in dates:
            ret = rng.normal(mu, 0.004)  # low noise
            price = max(50.0, price * (1 + ret))
            vol = float(rng.integers(1e5, 1e7))
            rows.append(
                {
                    "date": d,
                    "ticker": f"T{j:02d}",
                    "name": f"T{j:02d}",
                    "prev_close": prev,
                    "open": price,
                    "first_trade": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price,
                    "change": price - prev,
                    "volume": vol,
                    "value": vol * price,
                    "frequency": 100.0,
                    "foreign_buy": 0.0,
                    "foreign_sell": 0.0,
                    "listed_shares": 1e9,
                    "tradeable_shares": 5e8,
                    "weight_for_index": 0.01,
                    "bid": price * 0.999,
                    "bid_volume": 1e4,
                    "offer": price * 1.001,
                    "offer_volume": 1e4,
                    "remarks": "--U-2130000000H111------------",
                }
            )
            prev = price
    return pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True)


def test_train_produces_oos_predictions(wide_panel):
    cfg = _small_cfg()
    feats = build_features(clean_panel(wide_panel), cfg)
    res = train(feats, cfg, use_mlflow=False)
    assert {"date", "ticker", "pred", "label"}.issubset(res.oos_predictions.columns)
    assert len(res.oos_predictions) > 0
    assert len(res.fold_ics) == cfg["cv"]["n_splits"]
    assert set(res.feature_importance["feature"]) == set(feature_columns())


def test_mean_oos_rank_ic_is_finite(wide_panel):
    cfg = _small_cfg()
    feats = build_features(clean_panel(wide_panel), cfg)
    res = train(feats, cfg, use_mlflow=False)
    assert -1.0 <= res.mean_oos_rank_ic <= 1.0
    assert np.isfinite(res.oos_predictions["pred"]).all()


def test_train_recovers_strong_signal():
    """Positive control: with a strong learnable signal, OOS rank-IC must be > 0."""
    cfg = _small_cfg()
    feats = build_features(clean_panel(_strong_signal_panel()), cfg)
    res = train(feats, cfg, use_mlflow=False)
    assert res.mean_oos_rank_ic > 0.05
