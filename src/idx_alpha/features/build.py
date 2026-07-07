"""Assemble the point-in-time feature matrix.

Pipeline: cleaned panel -> raw features (momentum, flow, liquidity, microstructure) ->
forward-return label -> cross-sectional standardization *within each date*. The
standardized ``*_z`` columns are the model inputs.

Cross-sectional standardization is done per date using only that date's cross-section
(no global scaler), which is required to avoid leakage across time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config
from idx_alpha.features.flow import FLOW_FEATURES, add_flow_features
from idx_alpha.features.liquidity import LIQUIDITY_FEATURES, add_liquidity_features
from idx_alpha.features.microstructure import (
    MICROSTRUCTURE_FEATURES,
    add_microstructure_features,
)
from idx_alpha.features.momentum import MOMENTUM_FEATURES, add_momentum_features
from idx_alpha.labels import add_forward_return, label_col

# Base feature set (Phase 3): momentum + flow. Kept as the default for stability.
RAW_FEATURES = MOMENTUM_FEATURES + FLOW_FEATURES
# Wide feature set (Phase 6): base + liquidity + microstructure.
ALL_FEATURES = MOMENTUM_FEATURES + FLOW_FEATURES + LIQUIDITY_FEATURES + MICROSTRUCTURE_FEATURES


def active_raw_features(cfg: dict | None = None) -> list[str]:
    """Return the raw feature list selected by config ``features.feature_set``."""
    if cfg is None:
        cfg = load_config()
    return ALL_FEATURES if cfg["features"].get("feature_set") == "wide" else RAW_FEATURES


def feature_columns(raw_features: list[str] | None = None) -> list[str]:
    """Standardized model-input column names (``*_z``)."""
    if raw_features is None:
        raw_features = RAW_FEATURES
    return [f"{c}_z" for c in raw_features]


def cross_sectional_standardize(
    df: pd.DataFrame, cols: list[str], winsorize_z: float = 5.0
) -> pd.DataFrame:
    """Z-score ``cols`` within each date, winsorized to +/- winsorize_z.

    Uses only within-date information. Adds ``{col}_z`` columns.
    """
    out = df.copy()
    grp = out.groupby("date", sort=False)
    for c in cols:
        mean = grp[c].transform("mean")
        std = grp[c].transform("std")
        z = (out[c] - mean) / std.replace(0.0, np.nan)
        # Degenerate cross-section (all names equal -> std 0) carries no signal:
        # set present values to neutral 0 rather than NaN, but keep NaN where the
        # raw value is itself missing.
        z = z.mask((std == 0.0) & out[c].notna(), 0.0)
        out[f"{c}_z"] = z.clip(-winsorize_z, winsorize_z)
    return out


def build_features(
    cleaned: pd.DataFrame,
    cfg: dict | None = None,
    raw_features: list[str] | None = None,
) -> pd.DataFrame:
    """Build the feature matrix from a cleaned panel.

    Computes all available raw features, then standardizes the requested subset
    (default: base RAW_FEATURES). Returns keys (date, ticker), reference columns,
    the raw + standardized features, and the forward-return label.
    """
    if cfg is None:
        cfg = load_config()
    if raw_features is None:
        raw_features = RAW_FEATURES

    df = add_momentum_features(cleaned, cfg)
    df = add_flow_features(df, cfg)
    df = add_liquidity_features(df, cfg)
    df = add_microstructure_features(df, cfg)
    df = add_forward_return(df, cfg=cfg)

    winsor = float(cfg["features"]["winsorize_z"])
    df = cross_sectional_standardize(df, raw_features, winsor)

    keep = (
        ["date", "ticker", "close", "value", "no_trade"]
        + raw_features
        + [f"{c}_z" for c in raw_features]
        + [label_col(cfg)]
    )
    keep = [c for c in keep if c in df.columns]
    return df[keep].reset_index(drop=True)


def compute_rank_ic(
    df: pd.DataFrame, pred_col: str, label: str, min_names: int = 20
) -> tuple[float, pd.Series]:
    """Mean cross-sectional rank information coefficient (Spearman) over dates.

    For each date, computes the Spearman correlation between ``pred_col`` and
    ``label`` across names (dropping NaNs), then averages the per-date ICs.
    Returns (mean_ic, per_date_ic_series).
    """
    ics: dict[pd.Timestamp, float] = {}
    for date, g in df[["date", pred_col, label]].dropna().groupby("date", sort=True):
        if len(g) < min_names:
            continue
        r1 = g[pred_col].rank()
        r2 = g[label].rank()
        if r1.std() == 0 or r2.std() == 0:
            continue
        ics[date] = float(np.corrcoef(r1, r2)[0, 1])
    s = pd.Series(ics, name="rank_ic").sort_index()
    return (float(s.mean()) if len(s) else float("nan")), s
