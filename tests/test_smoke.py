"""Phase 1 smoke tests: package imports, config loads, synthetic panel is well-formed."""

from __future__ import annotations

import idx_alpha
from idx_alpha.config import load_config
from idx_alpha.data.load import RAW_COLUMNS


def test_version():
    assert idx_alpha.__version__


def test_config_loads():
    cfg = load_config()
    assert cfg["labels"]["horizon_k"] == 5
    assert cfg["backtest"]["cost_bps_roundtrip"] > 0


def test_synthetic_panel_schema(synthetic_panel):
    assert list(synthetic_panel.columns) == RAW_COLUMNS
    assert (synthetic_panel["close"] > 0).all()
    # No-trade days exist and carry zero volume with zero price fields.
    no_trade = synthetic_panel["volume"] == 0
    assert no_trade.any()
    assert (synthetic_panel.loc[no_trade, "open"] == 0).all()
