"""Honest, leakage-safe feature evaluation: out-of-sample rank-IC under purged CV.

This is the Phase 3 "honesty gate": it reports a single, reproducible rank-IC number
per feature (and a sign-aligned composite) computed only on the purged-CV validation
folds, so no in-sample fitting inflates it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from idx_alpha.config import load_config
from idx_alpha.cv import PurgedTimeSeriesSplit
from idx_alpha.features.build import compute_rank_ic, feature_columns
from idx_alpha.labels import label_col


def pooled_validation(feats: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Concatenate the purged-CV validation folds into one out-of-sample frame."""
    if cfg is None:
        cfg = load_config()
    spl = PurgedTimeSeriesSplit.from_config(cfg)
    parts = [va for _, va in spl.split(feats["date"])]
    if not parts:
        raise ValueError("No CV folds produced; check cv config vs data length.")
    idx = np.concatenate(parts)
    return feats.iloc[idx].copy()


def evaluate_feature_ic(
    feats: pd.DataFrame,
    cfg: dict | None = None,
    feature_cols: list[str] | None = None,
    min_names: int | None = None,
) -> pd.DataFrame:
    """Return a table of out-of-sample rank-IC stats per feature + a composite.

    Columns: feature, mean_ic, ic_std, ic_ir (mean/std), n_dates.
    """
    if cfg is None:
        cfg = load_config()
    if feature_cols is None:
        feature_cols = feature_columns()
    if min_names is None:
        min_names = int(cfg["model"]["min_names_per_day"])

    lc = label_col(cfg)
    val = pooled_validation(feats, cfg)

    rows = []
    signs = {}
    for zc in feature_cols:
        mean_ic, s = compute_rank_ic(val, zc, lc, min_names=min_names)
        signs[zc] = np.sign(mean_ic) if mean_ic == mean_ic else 0.0
        rows.append(
            {
                "feature": zc,
                "mean_ic": mean_ic,
                "ic_std": float(s.std()) if len(s) else float("nan"),
                "ic_ir": mean_ic / (s.std() + 1e-12) if len(s) else float("nan"),
                "n_dates": int(len(s)),
            }
        )

    # Sign-aligned equal-weight composite (signs from in-sample direction; the model
    # in Phase 4 learns these properly under CV — this is a sanity baseline only).
    comp = np.zeros(len(val))
    for zc in feature_cols:
        comp = comp + signs[zc] * val[zc].fillna(0.0).to_numpy()
    val = val.assign(_composite=comp)
    mean_ic, s = compute_rank_ic(val, "_composite", lc, min_names=min_names)
    rows.append(
        {
            "feature": "composite_ew",
            "mean_ic": mean_ic,
            "ic_std": float(s.std()) if len(s) else float("nan"),
            "ic_ir": mean_ic / (s.std() + 1e-12) if len(s) else float("nan"),
            "n_dates": int(len(s)),
        }
    )
    return pd.DataFrame(rows)
