"""Generate today's cross-sectional ranking from a trained model bundle.

Shared by the CLI and the FastAPI service: load cleaned data -> build point-in-time
features for the as-of date -> apply the liquidity filter -> score with the booster ->
rank. Also reports feature drift (PSI) for the as-of cross-section.
"""

from __future__ import annotations

import pandas as pd

from idx_alpha.config import load_config
from idx_alpha.features.build import build_features
from idx_alpha.monitoring import drift_status, psi_for_frame
from idx_alpha.universe import add_tradeable_flag


def generate_rankings(
    cleaned: pd.DataFrame,
    bundle: dict,
    cfg: dict | None = None,
    as_of: str | pd.Timestamp | None = None,
    top_n: int | None = None,
) -> dict:
    """Return today's ranking plus drift diagnostics.

    Result: {as_of, n_tradeable, rankings: DataFrame, drift: {feature: {psi, status}}}.
    """
    if cfg is None:
        cfg = load_config()
    meta = bundle["meta"]
    raw_features = meta["raw_features"]
    feat_cols = meta["features"]
    if top_n is None:
        top_n = int(cfg["serving"]["top_n"])

    feats = build_features(cleaned, cfg, raw_features=raw_features)
    flagged = add_tradeable_flag(cleaned, cfg)[["date", "ticker", "tradeable"]]
    feats = feats.merge(flagged, on=["date", "ticker"], how="left")

    if as_of is None:
        as_of = feats["date"].max()
    as_of = pd.Timestamp(as_of)

    day = feats[feats["date"] == as_of].copy()
    day = day[day["tradeable"].fillna(False)]
    # LightGBM handles per-feature NaN natively; only drop names with no features.
    day = day.dropna(subset=feat_cols, how="all")
    if len(day):
        day["pred"] = bundle["booster"].predict(day[feat_cols])
        day = day.sort_values("pred", ascending=False).reset_index(drop=True)
        day["rank"] = day.index + 1
        day["percentile"] = 1.0 - day.index / max(len(day) - 1, 1)

    # Drift for the as-of cross-section vs the frozen training reference.
    drift = {}
    ref = meta.get("drift_reference", {})
    if ref:
        psis = psi_for_frame(ref, feats[feats["date"] == as_of], raw_features)
        drift = {f: {"psi": v, "status": drift_status(v)} for f, v in psis.items()}

    cols = ["rank", "ticker", "pred", "percentile", "close"]
    rankings = day[[c for c in cols if c in day.columns]].head(top_n)
    return {
        "as_of": str(as_of.date()),
        "n_tradeable": int(len(day)),
        "rankings": rankings,
        "drift": drift,
    }
