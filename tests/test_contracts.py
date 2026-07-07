"""Tests for the Pandera data contracts."""

from __future__ import annotations

import pandas as pd
import pytest

from idx_alpha.data.clean import clean_panel
from idx_alpha.data.contracts import pa, validate_cleaned, validate_raw


def test_raw_contract_accepts_synthetic(synthetic_panel):
    validated = validate_raw(synthetic_panel)
    assert len(validated) == len(synthetic_panel)


def test_raw_contract_rejects_nonpositive_close(synthetic_panel):
    bad = synthetic_panel.copy()
    bad.loc[0, "close"] = 0.0
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(bad)


def test_raw_contract_rejects_duplicate_key(synthetic_panel):
    dup = pd.concat([synthetic_panel, synthetic_panel.iloc[[0]]], ignore_index=True)
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(dup)


def test_cleaned_contract_accepts_cleaned(synthetic_panel):
    cleaned = clean_panel(synthetic_panel)
    validated = validate_cleaned(cleaned)
    assert "daily_return" in validated.columns
    assert validated["split_factor"].gt(0).all()


def test_cleaned_contract_rejects_zero_price_field(synthetic_panel):
    cleaned = clean_panel(synthetic_panel)
    cleaned.loc[cleaned.index[0], "open"] = 0.0  # must be >0 or NaN, never 0
    with pytest.raises(pa.errors.SchemaErrors):
        validate_cleaned(cleaned)
