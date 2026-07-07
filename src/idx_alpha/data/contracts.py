"""Pandera data contracts for the raw and cleaned panels.

These schemas are the enforceable interface between pipeline stages. The raw schema
is permissive about the documented quirks (0-valued price fields, sentinels); the
cleaned schema is stricter (those fields are now NaN, never 0), which is what makes
the cleaning step verifiable rather than implicit.
"""

from __future__ import annotations

import pandas as pd

try:  # pandera >= 0.20 splits out the pandas backend
    import pandera.pandas as pa
    from pandera.pandas import Check, Column, DataFrameSchema
except ImportError:  # pragma: no cover - older pandera
    import pandera as pa
    from pandera import Check, Column, DataFrameSchema

_NONNEG = Check.ge(0)
_POS = Check.gt(0)

# --- Raw panel -----------------------------------------------------------
# Permissive: price fields may legitimately be 0 (no print / no-trade), and
# first_trade may carry a large negative sentinel. We only hard-require the
# invariants that always hold in the source data.
raw_schema = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", nullable=False, coerce=True),
        "ticker": Column(str, nullable=False, coerce=True),
        "name": Column(str, nullable=True, coerce=True),
        "prev_close": Column(float, _NONNEG, nullable=True, coerce=True),
        "open": Column(float, nullable=True, coerce=True),
        "first_trade": Column(float, nullable=True, coerce=True),
        "high": Column(float, _NONNEG, nullable=True, coerce=True),
        "low": Column(float, _NONNEG, nullable=True, coerce=True),
        "close": Column(float, _POS, nullable=False, coerce=True),
        "change": Column(float, nullable=True, coerce=True),
        "volume": Column(float, _NONNEG, nullable=True, coerce=True),
        "value": Column(float, _NONNEG, nullable=True, coerce=True),
        "frequency": Column(float, _NONNEG, nullable=True, coerce=True),
        "foreign_buy": Column(float, _NONNEG, nullable=True, coerce=True),
        "foreign_sell": Column(float, _NONNEG, nullable=True, coerce=True),
        "listed_shares": Column(float, _NONNEG, nullable=True, coerce=True),
        "tradeable_shares": Column(float, _NONNEG, nullable=True, coerce=True),
        "weight_for_index": Column(float, nullable=True, coerce=True),
        "bid": Column(float, _NONNEG, nullable=True, coerce=True),
        "bid_volume": Column(float, _NONNEG, nullable=True, coerce=True),
        "offer": Column(float, _NONNEG, nullable=True, coerce=True),
        "offer_volume": Column(float, _NONNEG, nullable=True, coerce=True),
        "remarks": Column(str, nullable=True, coerce=True),
    },
    strict=False,
    coerce=True,
    unique=["date", "ticker"],
    name="raw_panel",
)

# --- Cleaned panel -------------------------------------------------------
# Stricter: 0-valued prices have become NaN (>0 where present), and the derived
# columns must be well-formed.
cleaned_schema = DataFrameSchema(
    {
        "date": Column("datetime64[ns]", nullable=False, coerce=True),
        "ticker": Column(str, nullable=False, coerce=True),
        "close": Column(float, _POS, nullable=False, coerce=True),
        "prev_close": Column(float, _POS, nullable=True, coerce=True),
        "open": Column(float, _POS, nullable=True, coerce=True),
        "first_trade": Column(float, _POS, nullable=True, coerce=True),
        "high": Column(float, _POS, nullable=True, coerce=True),
        "low": Column(float, _POS, nullable=True, coerce=True),
        "bid": Column(float, _POS, nullable=True, coerce=True),
        "offer": Column(float, _POS, nullable=True, coerce=True),
        "volume": Column(float, _NONNEG, nullable=True, coerce=True),
        "value": Column(float, _NONNEG, nullable=True, coerce=True),
        "no_trade": Column(bool, nullable=False, coerce=True),
        "daily_return": Column(float, Check.in_range(-0.95, 20.0), nullable=True, coerce=True),
        "split_factor": Column(float, _POS, nullable=False, coerce=True),
        "is_corp_action": Column(bool, nullable=False, coerce=True),
        "adj_close": Column(float, _POS, nullable=False, coerce=True),
        "rmk_is_ex": Column(bool, nullable=False, coerce=True),
        "rmk_is_cum": Column(bool, nullable=False, coerce=True),
    },
    strict=False,
    coerce=True,
    unique=["date", "ticker"],
    name="cleaned_panel",
)


def validate_raw(df: pd.DataFrame, lazy: bool = True) -> pd.DataFrame:
    """Validate a raw panel against ``raw_schema``. Returns the validated frame."""
    return raw_schema.validate(df, lazy=lazy)


def validate_cleaned(df: pd.DataFrame, lazy: bool = True) -> pd.DataFrame:
    """Validate a cleaned panel against ``cleaned_schema``."""
    return cleaned_schema.validate(df, lazy=lazy)


__all__ = [
    "raw_schema",
    "cleaned_schema",
    "validate_raw",
    "validate_cleaned",
    "pa",
]
