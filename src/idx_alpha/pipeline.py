"""Orchestration: raw -> cleaned -> features, with on-disk persistence.

These helpers wire the stages together and validate against the data contracts at the
boundaries, so a single call reproduces the processed artifacts.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from idx_alpha.config import load_config, resolve_data_path
from idx_alpha.data.clean import clean_panel
from idx_alpha.data.contracts import validate_cleaned, validate_raw
from idx_alpha.data.load import load_panel
from idx_alpha.features.build import active_raw_features, build_features


def run_clean(cfg: dict | None = None, validate: bool = True, persist: bool = True) -> pd.DataFrame:
    """Load raw panel, validate, clean, validate, optionally persist to parquet."""
    if cfg is None:
        cfg = load_config()
    raw = load_panel(cfg["data"]["raw_path"])
    if validate:
        validate_raw(raw)
    cleaned = clean_panel(raw, cfg)
    if validate:
        validate_cleaned(cleaned)
    if persist:
        out = resolve_data_path(cfg["data"]["cleaned_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_parquet(out, index=False)
    return cleaned


def run_features(
    cleaned: pd.DataFrame | None = None,
    cfg: dict | None = None,
    persist: bool = True,
    raw_features: list[str] | None = None,
) -> pd.DataFrame:
    """Build the feature matrix from cleaned data (loading/cleaning if needed)."""
    if cfg is None:
        cfg = load_config()
    if cleaned is None:
        cleaned_path = resolve_data_path(cfg["data"]["cleaned_path"])
        cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else run_clean(cfg)
    if raw_features is None:
        raw_features = active_raw_features(cfg)
    feats = build_features(cleaned, cfg, raw_features=raw_features)
    if persist:
        out = resolve_data_path(cfg["data"]["features_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        feats.to_parquet(out, index=False)
    return feats


def load_or_build_features(cfg: dict | None = None) -> pd.DataFrame:
    """Return the feature matrix, rebuilding from raw if the parquet is absent."""
    if cfg is None:
        cfg = load_config()
    path = resolve_data_path(cfg["data"]["features_path"])
    if path.exists():
        return pd.read_parquet(path)
    return run_features(cfg=cfg)


def _exists(rel: str) -> bool:
    return Path(resolve_data_path(rel)).exists()
