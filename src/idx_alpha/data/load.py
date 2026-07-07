"""Read the raw IDX panel parquet into a DataFrame."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from idx_alpha.config import load_config, resolve_data_path

RAW_COLUMNS = [
    "date",
    "ticker",
    "name",
    "prev_close",
    "open",
    "first_trade",
    "high",
    "low",
    "close",
    "change",
    "volume",
    "value",
    "frequency",
    "foreign_buy",
    "foreign_sell",
    "listed_shares",
    "tradeable_shares",
    "weight_for_index",
    "bid",
    "bid_volume",
    "offer",
    "offer_volume",
    "remarks",
]


def load_panel(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw EOD panel, sorted by (ticker, date).

    Parameters
    ----------
    path : optional
        Override the parquet path. Defaults to config `data.raw_path`.
    """
    if path is None:
        cfg = load_config()
        path = cfg["data"]["raw_path"]
    parquet_path = resolve_data_path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Raw panel not found at {parquet_path}. "
            "Run `dvc pull` to fetch it, or place panel.parquet under data/raw/."
        )
    df = pd.read_parquet(parquet_path)
    df["ticker"] = df["ticker"].astype("string")
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["ticker", "date"]).reset_index(drop=True)
