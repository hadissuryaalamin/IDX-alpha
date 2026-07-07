"""Feature-drift monitoring via Population Stability Index (PSI).

Cross-sectional standardization forces each day's standardized features to ~N(0,1), so
drift is monitored on the *raw* feature distributions instead. We freeze a reference
distribution from the training window (bin edges + expected proportions) and, on any
later date, score the PSI of that day's cross-section against the reference.

PSI interpretation (industry convention): < 0.1 stable, 0.1-0.25 moderate shift,
> 0.25 significant shift (consider retraining).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def build_reference(feats_train: pd.DataFrame, raw_features: list[str], n_bins: int = 10) -> dict:
    """Freeze reference quantile bins and proportions per raw feature."""
    ref: dict = {}
    for f in raw_features:
        x = feats_train[f].dropna().to_numpy()
        if len(x) < n_bins * 5:
            continue
        edges = np.unique(np.quantile(x, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            continue
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(x, bins=edges)
        props = counts / counts.sum()
        ref[f] = {"edges": edges.tolist(), "props": props.tolist()}
    return ref


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    eps = 1e-6
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_for_frame(reference: dict, feats_current: pd.DataFrame, raw_features: list[str]) -> dict:
    """Compute PSI per feature for the current cross-section vs the reference."""
    out: dict = {}
    for f in raw_features:
        if f not in reference:
            continue
        edges = np.array(reference[f]["edges"], dtype=float)
        expected = np.array(reference[f]["props"], dtype=float)
        x = feats_current[f].dropna().to_numpy()
        if len(x) == 0:
            out[f] = float("nan")
            continue
        counts, _ = np.histogram(x, bins=edges)
        actual = counts / max(counts.sum(), 1)
        out[f] = _psi(expected, actual)
    return out


def drift_status(psi_value: float) -> str:
    if psi_value != psi_value:  # NaN
        return "unknown"
    if psi_value >= PSI_SIGNIFICANT:
        return "significant"
    if psi_value >= PSI_MODERATE:
        return "moderate"
    return "stable"
