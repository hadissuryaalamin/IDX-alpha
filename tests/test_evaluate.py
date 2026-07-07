"""Tests for the honesty-gate evaluation (out-of-sample rank-IC)."""

from __future__ import annotations

import copy

from idx_alpha.config import load_config
from idx_alpha.data.clean import clean_panel
from idx_alpha.evaluate import evaluate_feature_ic, pooled_validation
from idx_alpha.features.build import build_features


def _small_cfg():
    cfg = copy.deepcopy(load_config())
    # Shrink CV so the 120-day synthetic panel yields folds.
    cfg["cv"]["n_splits"] = 2
    cfg["cv"]["min_train_days"] = 40
    cfg["cv"]["embargo_days"] = 5
    return cfg


def test_pooled_validation_is_out_of_sample(synthetic_panel):
    cfg = _small_cfg()
    feats = build_features(clean_panel(synthetic_panel), cfg)
    val = pooled_validation(feats, cfg)
    # Validation excludes the initial training window (first min_train_days).
    assert 0 < len(val) < len(feats)


def test_evaluate_returns_composite_row(synthetic_panel):
    cfg = _small_cfg()
    feats = build_features(clean_panel(synthetic_panel), cfg)
    table = evaluate_feature_ic(feats, cfg, min_names=2)
    assert "composite_ew" in set(table["feature"])
    assert {"mean_ic", "ic_std", "ic_ir", "n_dates"}.issubset(table.columns)
